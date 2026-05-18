"""
Setup: create HydraDB tenant and ingest sample knowledge.
Run once before using context_compiler.py.
"""

import os
import time
import asyncio
from dotenv import load_dotenv
from hydra_db import AsyncHydraDB

load_dotenv()

TENANT_ID = os.environ["TENANT_ID"]
hydra = AsyncHydraDB(token=os.environ["HYDRA_DB_API_KEY"])

# Sample knowledge — replace with real papers/docs
SAMPLE_DOCS = [
    {
        "source_id": "neural_computers_overview",
        "text": (
            "Neural Computers are computing systems that use neural network architectures "
            "as their fundamental computational substrate. Proposed by Zhuge and Schmidhuber, "
            "they differ from Traditional Computers by replacing von Neumann architecture "
            "with learned representations. Neural Computers enable systems like GWM-1 and "
            "Runway Characters. Key paper: arXiv:2604.06425."
        ),
    },
    {
        "source_id": "attention_mechanism",
        "text": (
            "The Attention Mechanism, introduced in 'Attention Is All You Need' (Vaswani et al. 2017), "
            "enables Transformer Architecture by allowing models to weigh token relationships. "
            "Mamba/SSM contradicts the attention approach by replacing quadratic attention "
            "with linear recurrence. Karpathy and Schmidhuber have both written on attention limits."
        ),
    },
    {
        "source_id": "mamba_vs_transformer",
        "text": (
            "Mamba (Gu & Dao, 2023) proposes State Space Models as an alternative to Transformers. "
            "Mamba contradicts the Transformer Architecture claim that attention is necessary for "
            "long-range dependencies. Mamba enables efficient long-context processing. "
            "The debate between SSM and Attention is unresolved as of 2026."
        ),
    },
]


async def setup():
    # 1. Create tenant (idempotent — 409 if exists is fine)
    try:
        await hydra.tenant.create(tenant_id=TENANT_ID)
        print(f"Tenant '{TENANT_ID}' created.")
    except Exception as e:
        if "409" in str(e) or "already exists" in str(e).lower():
            print(f"Tenant '{TENANT_ID}' already exists, continuing.")
        else:
            raise

    # 2. Wait for infra
    print("Waiting for tenant infra...")
    for _ in range(30):
        status = await hydra.tenant.get_infra_status(tenant_id=TENANT_ID)
        infra = status.infra if hasattr(status, "infra") else status.get("infra", {})
        vs = infra.get("vectorstore_status", [False, False]) if isinstance(infra, dict) else getattr(infra, "vectorstore_status", [False, False])
        gs = infra.get("graph_status", False) if isinstance(infra, dict) else getattr(infra, "graph_status", False)
        if gs and all(vs):
            print("Infra ready.")
            break
        time.sleep(2)

    # 3. Ingest sample docs as text
    source_ids = []
    for doc in SAMPLE_DOCS:
        # HydraDB upload.knowledge accepts files; for plain text use add_memory
        # with infer=False to store verbatim knowledge chunks
        result = await hydra.upload.add_memory(
            tenant_id=TENANT_ID,
            memories=[{
                "source_id": doc["source_id"],
                "text": doc["text"],
                "infer": False,
                "title": doc["source_id"].replace("_", " ").title(),
            }]
        )
        sid = result.results[0].source_id if hasattr(result, "results") else doc["source_id"]
        source_ids.append(sid)
        print(f"Ingested: {doc['source_id']}")

    # 4. Wait for processing
    print("Waiting for indexing...")
    for _ in range(30):
        resp = await hydra.upload.verify_processing(
            tenant_id=TENANT_ID,
            file_ids=",".join(source_ids),
        )
        statuses = resp.statuses if hasattr(resp, "statuses") else resp.get("statuses", [])
        if all(s.get("indexing_status") == "completed" if isinstance(s, dict)
               else getattr(s, "indexing_status", "") == "completed"
               for s in statuses):
            print("All docs indexed.")
            break
        time.sleep(3)

    print("\nSetup complete. Run context_compiler.py to test Layer 1.")


if __name__ == "__main__":
    asyncio.run(setup())
