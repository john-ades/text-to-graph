"""Local-only clients for the optional Graphiti reader."""

import asyncio
import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from itertools import batched
from urllib.parse import urlsplit

from . import models
from .catalog import asset_path

os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.bulk_utils import RawEpisode


def template(schema, definitions):
    if "$ref" in schema:
        return template(definitions[schema["$ref"].split("/")[-1]], definitions)
    if "anyOf" in schema:
        return template(
            next(s for s in schema["anyOf"] if s.get("type") != "null"), definitions
        )
    if "enum" in schema:
        return list(schema["enum"])
    kind = schema["type"]
    if kind == "object":
        return {k: template(v, definitions) for k, v in schema["properties"].items()}
    if kind == "array":
        return [template(schema["items"], definitions)]
    return {
        "string": "string",
        "integer": "integer",
        "boolean": "boolean",
        "number": "number",
    }[kind]


class LocalNuExtract(LLMClient):
    def __init__(self):
        super().__init__(LLMConfig(model="NuExtract3", temperature=0, max_tokens=2048))

    async def _generate_response(
        self, messages, response_model, max_tokens, model_size, *, model=None
    ):
        from mlx_vlm import generate

        def infer():
            schema = response_model.model_json_schema()
            structure = template(schema, schema.get("$defs", {}))
            generator, processor = models.extractor()
            content = "\n".join(m.content for m in messages if m.role != "system")
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": content}]}],
                instructions="\n".join(
                    m.content for m in messages if m.role == "system"
                ),
                template=json.dumps(structure),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            answer = generate(
                generator,
                processor,
                prompt=prompt,
                max_tokens=min(2048, max_tokens),
                temperature=0,
                verbose=False,
            )
            return response_model.model_validate_json(answer.text).model_dump()

        return await asyncio.wrap_future(models._metal_worker.submit(infer))


class LocalEmbeddings(EmbedderClient, CrossEncoderClient):
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        path = asset_path("hf/graphiti-e5")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    async def create_batch(self, input_data_list):
        import torch

        if not input_data_list:
            return []
        inputs = self.tokenizer(
            ["query: " + s for s in input_data_list],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors = (hidden * mask).sum(1) / mask.sum(1)
            return torch.nn.functional.normalize(vectors).tolist()

    async def create(self, input_data):
        items = [input_data] if isinstance(input_data, str) else input_data
        return (await self.create_batch(items))[0]

    async def rank(self, query, passages):
        q, *vectors = await self.create_batch([query, *passages])
        return sorted(
            (
                (p, sum(a * b for a, b in zip(q, v, strict=True)))
                for p, v in zip(passages, vectors, strict=True)
            ),
            key=lambda item: -item[1],
        )


@lru_cache(maxsize=1)
def embeddings():
    return LocalEmbeddings()


def generator(endpoint=None):
    if not endpoint:
        return LocalNuExtract()
    if (
        urlsplit(endpoint).hostname not in {"127.0.0.1", "::1"}
        or urlsplit(endpoint).scheme != "http"
    ):
        raise ValueError("Graphiti generation requires a loopback HTTP endpoint")
    import httpx
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from openai import AsyncOpenAI

    model = os.getenv("TEXT_TO_GRAPH_GRAPHITI_MODEL")
    if not model:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=10) as client:
            listing = client.get(endpoint.rstrip("/") + "/models")
            listing.raise_for_status()
            available = listing.json()["data"]
        if len(available) != 1:
            raise ValueError("Select an endpoint model with TEXT_TO_GRAPH_GRAPHITI_MODEL")
        model = available[0]["id"]
    return OpenAIGenericClient(
        LLMConfig(
            base_url=endpoint,
            api_key="local",
            temperature=0,
            model=model,
            small_model=model,
        ),
        client=AsyncOpenAI(
            base_url=endpoint,
            api_key="local",
            http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False),
        ),
        max_tokens=2048,
    )


async def read_episodes(chunks, client):
    embedder = embeddings()
    graph = Graphiti(
        graph_driver=RelateDriver(),
        llm_client=client,
        embedder=embedder,
        cross_encoder=embedder,
        max_coroutines=1,
    )
    try:
        await graph.build_indices_and_constraints()
        episodes = [
            RawEpisode(
                name=str(i),
                content=text,
                source=EpisodeType.text,
                source_description="Original document passage",
                reference_time=datetime(2000, 1, 1, tzinfo=UTC),
            )
            for i, (_, text) in enumerate(chunks)
        ]
        indices, names, edges = {}, {}, {}
        for batch in batched(episodes, 8):
            result = await graph.add_episode_bulk(
                list(batch), use_combined_extraction=True, strict_edge_types=False
            )
            indices.update((ep.uuid, int(ep.name)) for ep in result.episodes)
            names.update((node.uuid, node.name) for node in result.nodes)
            edges.update((edge.uuid, edge) for edge in result.edges)
        return [
            {
                "fact": edge.fact,
                "relation": edge.name,
                "source": names.get(edge.source_node_uuid),
                "target": names.get(edge.target_node_uuid),
                "episodes": [indices[e] for e in edge.episodes if e in indices],
            }
            for edge in edges.values()
        ]
    finally:
        await graph.close()
