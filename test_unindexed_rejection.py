"""Tests for terminal rejection of generated unindexed-motif designs."""

import json

from alphaprotein_novo.data import design_manifest
from run_generator import (
    _quarantine_completed_design,
    _write_unindexed_rejection,
    read_unindexed_rejection,
    unindexed_motif_rejection_reason,
    write_job_index,
)


def test_unindexed_rejection_requires_all_requested_residues():
  assert unindexed_motif_rejection_reason({
      'unindexed_motif_num_unmatched_residues': 0,
  }) is None
  assert unindexed_motif_rejection_reason({
      'unindexed_motif_num_unmatched_residues': 1,
  }) == (
      'Unindexed motif matching left 1 requested residue(s) unmatched.'
  )


def test_rejected_design_is_indexed_and_resumed_as_rejected(tmp_path):
  motif_path = tmp_path / 'motif.cif'
  motif_path.write_text('fixture')
  job = design_manifest.DesignJob(
      name='unindexed',
      input_file=str(motif_path),
      motif_str='120',
      unindexed_motif_residues='A1,B1',
      is_author_naming=False,
      num_designs=1,
  )
  design = design_manifest.expand_designs(job)[0]
  metadata_root = tmp_path / 'metadata'
  metrics = {
      'unindexed_motif_num_unmatched_residues': 1,
      'unindexed_motif_matched_residues': '91',
  }
  reason = unindexed_motif_rejection_reason(metrics)
  assert reason is not None
  _write_unindexed_rejection(metadata_root, design, metrics, reason)

  write_job_index(job, metadata_root, [design], completed_design_nums=set())

  index = json.loads((metadata_root / design_manifest.INDEX_FILENAME).read_text())
  record = index['designs'][0]
  assert record['status'] == 'rejected_unindexed_motif'
  assert record['rejection_reason'] == reason
  assert record['unindexed_motif_metrics'] == metrics
  assert read_unindexed_rejection(metadata_root, design)['metrics'] == metrics
  assert not design.is_complete(metadata_root)


def test_completed_unmatched_design_is_quarantined_from_downstream_inputs(tmp_path):
  motif_path = tmp_path / 'motif.cif'
  motif_path.write_text('fixture')
  job = design_manifest.DesignJob(
      name='unindexed',
      input_file=str(motif_path),
      motif_str='120',
      unindexed_motif_residues='A1,B1',
      is_author_naming=False,
      num_designs=1,
  )
  design = design_manifest.expand_designs(job)[0]
  generation_dir = tmp_path / '01_generation'
  metadata_root = tmp_path / 'metadata'
  generation_dir.mkdir()
  metadata_root.mkdir()
  for suffix in (
      design_manifest.PDB_SUFFIX,
      design_manifest.CIF_SUFFIX,
      design_manifest.FASTA_SUFFIX,
      design_manifest.MOTIF_CIF_SUFFIX,
  ):
    (generation_dir / f'{design.prefix}{suffix}').write_text('bad design')
  (metadata_root / design.metadata_filename).write_text(json.dumps({
      'seed': design.seed,
      'unindexed_motif_metrics': {
          'unindexed_motif_num_unmatched_residues': 1,
          'unindexed_motif_matched_residues': '91',
      },
  }))

  _quarantine_completed_design(
      design,
      generation_dir,
      metadata_root,
      {'unindexed_motif_num_unmatched_residues': 1},
      'one source motif residue was unmatched',
  )

  assert not design.is_complete(metadata_root)
  assert not (generation_dir / f'{design.prefix}{design_manifest.FASTA_SUFFIX}').exists()
  assert read_unindexed_rejection(metadata_root, design)['reason'] == (
      'one source motif residue was unmatched'
  )

