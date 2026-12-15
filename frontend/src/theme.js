// One place for verdict labels + colours so badges and charts always match.
export const VERDICTS = {
  true:       { label: 'Reliable',     icon: '✔', color: '#2e7d32' },
  misleading: { label: 'Misleading',   icon: '◐', color: '#ef8f00' },
  false:      { label: 'Likely false', icon: '✖', color: '#c62828' },
  unverified: { label: 'Unverified',   icon: '?', color: '#607d8b' },
};

export const VERDICT_ORDER = ['true', 'misleading', 'false', 'unverified'];

// Short names for the four training datasets (the model's "areas").
export const DATASET_NAMES = {
  liar: 'Political claims',
  welfake: 'News articles',
  covid: 'Health / COVID',
  fakenewsnet: 'News / social posts',
};
