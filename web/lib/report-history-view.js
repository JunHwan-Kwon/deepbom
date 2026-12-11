// Presentation only. Storage, retention and artifact-bound reruns stay in the app.
export function renderReportHistoryList(root, snapshots, {
  selectedIds, rulepackVersion, onSelectionChange, onReopen, onDownload,
  onRerun, onNote, onDelete,
}) {
  const doc = root.ownerDocument;
  const element = (tag, className, text) => {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const expanded = root.querySelector('.older-reports')?.open || false;
  const rows = snapshots.map(snapshot => {
    const row = element('div', 'local-report-row');
    row.classList.toggle('selected', selectedIds.has(snapshot.id));
    const check = element('input'); check.type = 'checkbox';
    check.checked = selectedIds.has(snapshot.id);
    check.setAttribute('aria-label', `Select saved report ${snapshot.filename || 'unnamed'} from ${new Date(snapshot.updatedAt).toLocaleString()}`);
    check.addEventListener('change', () => {
      if (check.checked) selectedIds.add(snapshot.id); else selectedIds.delete(snapshot.id);
      row.classList.toggle('selected', check.checked); onSelectionChange();
    });
    const info = element('div', 'local-report-info');
    const title = element('strong', '', snapshot.filename || '(unnamed)');
    if (snapshot.rulepackVersion && snapshot.rulepackVersion !== rulepackVersion) {
      const drift = element('em', 'maturity-badge maturity-beta', 'rulepack updated');
      drift.title = `Audited with ${snapshot.rulepackVersion}; current is ${rulepackVersion}. Re-run to refresh estimates.`;
      title.append(' ', drift);
    }
    info.append(title,
      element('span', 'local-report-meta', `${snapshot.target} · ${snapshot.operatorCount} ops · ${new Date(snapshot.updatedAt).toLocaleString()} · run ×${snapshot.runCount} · ${snapshot.analyzerVersion}/${snapshot.rulepackVersion}${snapshot.userNote ? ` · 📝 ${snapshot.userNote}` : ''}`),
      element('span', 'local-report-sha', `SHA-256 ${(snapshot.sha256 || '').slice(0, 16)}…`));
    const actions = element('div', 'local-report-actions');
    for (const [label, hint, callback] of [
      ['Reopen', 'Reopen the saved report (original model not required)', onReopen],
      ['Download', 'Download the stored report markdown + snapshot JSON', onDownload],
      ['Rerun', 'Select the original artifact; its SHA-256 is checked before rerunning', onRerun],
      ['Note', 'Attach a note to this saved report', onNote],
      ['Delete', 'Delete this saved report', onDelete],
    ]) {
      const button = element('button', `secondary-action${label === 'Delete' ? ' danger' : ''}`, label);
      button.type = 'button'; button.title = hint;
      button.addEventListener('click', () => callback(snapshot)); actions.append(button);
    }
    row.append(check, info, actions); return row;
  });
  root.replaceChildren(...rows.slice(0, 5));
  if (rows.length > 5) {
    const older = element('details', 'older-reports');
    older.open = expanded || snapshots.slice(5).some(snapshot => selectedIds.has(snapshot.id));
    older.append(element('summary', '', `Show ${rows.length - 5} older reports`), ...rows.slice(5));
    root.append(older);
  }
}
