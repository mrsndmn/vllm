# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.attention.ops.sps_prediction import sps_prediction_attention


@pytest.mark.parametrize("real_query", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_document_bounded_slot_attention(real_query):
    torch.manual_seed(17)
    heads, page, dim = 2, 16, 64
    # Swap pages to exercise the physical block-table indirection.
    cache = torch.randn(2, heads, page, 2 * dim, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    positions = torch.tensor([15, 16, 17, 20], device="cuda")
    starts = torch.tensor([0, 16, 16, 19], device="cuda")
    q, pk, pv = torch.randn(3, 4, 1, heads, dim, device="cuda", dtype=torch.bfloat16)
    actual = sps_prediction_attention(
        q,
        pk,
        pv,
        cache,
        table,
        positions,
        doc_starts=starts,
        exclude_current=real_query,
    )
    keys, values = (
        cache[table[0].long()].transpose(1, 2).reshape(-1, heads, 2 * dim).chunk(2, -1)
    )
    for i, (start, pos) in enumerate(zip(starts.tolist(), positions.tolist())):
        end = pos + int(not real_query)
        k = torch.cat((keys[start:end], pk[i])).float()
        v = torch.cat((values[start:end], pv[i])).float()
        scores = (k * q[i].float()).sum(-1) * dim**-0.5
        expected = (scores.softmax(0).unsqueeze(-1) * v).sum(0)
        torch.testing.assert_close(
            actual[i, 0].float(), expected, rtol=0.006, atol=0.006
        )


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_group_slot_mask_matches_reference(bidirectional):
    torch.manual_seed(23)
    # Five slots force the kernel's padded slot range beyond the trained ones.
    heads, page, dim, horizons, tokens = 2, 16, 64, 5, 3
    cache = torch.randn(2, heads, page, 2 * dim, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    positions = torch.tensor([15, 16, 20], device="cuda")
    q, pk, pv = (
        torch.randn(tokens, horizons, heads, dim, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    actual = sps_prediction_attention(
        q, pk, pv, cache, table, positions, bidirectional=bidirectional
    )
    keys, values = (
        cache[table[0].long()].transpose(1, 2).reshape(-1, heads, 2 * dim).chunk(2, -1)
    )
    for i, pos in enumerate(positions.tolist()):
        for slot in range(horizons):
            visible = list(range(horizons)) if bidirectional else list(range(slot + 1))
            k = torch.cat((keys[: pos + 1], pk[i, visible])).float()
            v = torch.cat((values[: pos + 1], pv[i, visible])).float()
            scores = (k * q[i, slot].float()).sum(-1) * dim**-0.5
            expected = (scores.softmax(0).unsqueeze(-1) * v).sum(0)
            torch.testing.assert_close(
                actual[i, slot].float(), expected, rtol=0.006, atol=0.006
            )
