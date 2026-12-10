import assert from 'node:assert/strict';

// Reuse earlier receipt paths for unchanged models; an update may only add
// complete, identity-bound evidence for the same pinned model and file set.
export function mergeSearchPayloadCatalogs(catalogs) {
  const models = new Map(), seen = new Set();
  for (const [index, {path, catalog}] of catalogs.entries()) {
    assert.match(path, /^evidence\/models\/payload-checks\/[\w.-]+\/catalog\.json$/);
    assert(!seen.has(path), 'Duplicate payload catalog'); seen.add(path);
    assert.equal(catalog.schema, 'deepbom.full_payload_catalog.v1');
    const repositories = new Set();
    for (const model of catalog.models) {
      assert(!repositories.has(model.repository), 'Duplicate payload model'); repositories.add(model.repository);
      if (index) {
        const previous = models.get(model.repository)?.model;
        assert(previous, 'Payload update has no base model');
        for (const key of ['revision', 'planned_files', 'planned_bytes']) {
          assert.equal(model[key], previous[key], `Payload update changed ${key}`);
        }
        assert.equal(model.status, 'complete', 'Payload update must be complete');
        assert(model.planned_files > 0 && Number.isSafeInteger(model.planned_files));
        assert.equal(model.completed_files, model.planned_files);
        assert.equal(model.completed_files, model.files.length);
        assert.equal(model.verified_bytes, model.planned_bytes);
        const files = new Map(); let bytes = 0;
        for (const file of model.files) {
          assert(!files.has(file.path), 'Duplicate payload file');
          assert.match(file.file, /^files\/[a-f0-9]{64}\.json\.gz$/);
          assert.equal(file.status, 'complete');
          assert(Number.isSafeInteger(file.verified_bytes) && file.verified_bytes >= 0);
          for (const key of ['sha256', 'decoded_sha256', 'verified_file_sha256']) assert.match(file[key], /^[a-f0-9]{64}$/);
          files.set(file.path, file); bytes += file.verified_bytes;
        }
        assert.equal(bytes, model.verified_bytes);
        for (const old of previous.files) {
          const current = files.get(old.path);
          assert(current, 'Payload update dropped a verified file');
          for (const key of ['sha256', 'decoded_sha256', 'verified_file_sha256', 'verified_bytes']) {
            assert.equal(current[key], old[key], 'Payload update changed a verified receipt');
          }
        }
      }
      models.set(model.repository, {model, catalogPath: path});
    }
  }
  return models;
}
