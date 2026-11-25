"""Tests for content masking (redaction)."""

from __future__ import annotations

import pytest

from backend.ingestion.redaction import mask_content


def test_masks_block_ids_including_negative():
    assert (
        mask_content("Receiving block blk_-1608999687919862906 src") == "Receiving block <BLK> src"
    )
    assert mask_content("blk_42 and blk_-7") == "<BLK> and <BLK>"


def test_masks_ip_with_and_without_port():
    out = mask_content("src: /10.250.19.102:54106 dest: /10.250.19.102:50010")
    assert out == "src: /<IP> dest: /<IP>"
    assert mask_content("host 192.168.0.1 up") == "host <IP> up"


def test_masks_plain_numbers_and_embedded_digits():
    assert mask_content("size 67108864 bytes") == "size <NUM> bytes"
    assert mask_content("/mnt/data/subdir39/x") == "<PATH>"
    assert mask_content("node42 ready") == "node<NUM> ready"
    assert mask_content("job_200811092030_0001") == "job_<NUM>_<NUM>"


def test_masks_email_hex_uuid():
    assert mask_content("user bob.smith+x@example.com failed") == "user <EMAIL> failed"
    assert mask_content("addr 0xDEADbeef ok") == "addr <HEX> ok"
    assert mask_content("id 123e4567-e89b-12d3-a456-426614174000 end") == "id <UUID> end"


def test_no_sensitive_values_survive():
    out = mask_content("blk_-5 from 10.1.2.3:80 mail a@b.io code 0xff n=99")
    for leaked in ("blk_-5", "10.1.2.3", "a@b.io", "0xff", "99"):
        assert leaked not in out


@pytest.mark.parametrize(
    "text",
    [
        "Receiving block blk_-1 src: /10.0.0.1:1 dest: /10.0.0.2:2",
        "plain text with no variables",
        "",
        "a@b.com 0x1F 12345 blk_9 10.0.0.1",
    ],
)
def test_idempotent(text):
    once = mask_content(text)
    assert mask_content(once) == once


def test_constant_text_untouched():
    s = "PacketResponder for block terminating"
    assert mask_content(s) == s


def test_same_structure_different_values_collapse():
    a = mask_content("Receiving block blk_1 src: /10.0.0.1:5 dest: /10.0.0.2:6")
    b = mask_content("Receiving block blk_-99 src: /10.9.9.9:1234 dest: /10.8.8.8:50010")
    assert a == b


def test_masks_multi_segment_file_paths():
    assert mask_content(
        "Deleting block blk_-5 file /mnt/hadoop/dfs/data/current/subdir39/blk_-5"
    ) == ("Deleting block <BLK> file <PATH>")
    assert mask_content(
        "allocateBlock: /mnt/hadoop/mapred/system/job_2008_0001/job.jar. blk_1"
    ) == ("allocateBlock: <PATH> <BLK>")
    assert mask_content("/user/root/rand/_temporary/_task_1_0001_m_000002_0/part-00002") == "<PATH>"


def test_single_segment_slash_is_not_a_path():
    assert mask_content("src: /10.250.19.102:54106 dest: /10.250.19.102:50010") == (
        "src: /<IP> dest: /<IP>"
    )
    assert mask_content("from /10.0.0.1") == "from /<IP>"
