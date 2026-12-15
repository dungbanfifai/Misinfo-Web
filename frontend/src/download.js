// Save text as a file in the browser (no server round-trip).
export function downloadFile(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = Object.assign(document.createElement('a'), { href: url, download: filename });
  link.click();
  URL.revokeObjectURL(url);
}

export const downloadJson = (filename, data) =>
  downloadFile(filename, JSON.stringify(data, null, 2), 'application/json');

// One CSV row per object; quotes every cell so commas, quotes and new lines in the text are safe.
export function toCsv(rows, columns) {
  const cell = (value) => `"${String(value ?? '').replace(/"/g, '""')}"`;
  return [columns.map(cell).join(','), ...rows.map((row) => columns.map((c) => cell(row[c])).join(','))].join('\n');
}
