// Same rules as backend/validation.py, checked before sending so the user gets instant feedback.
// shortcut: the back end's langdetect step (Spanish/French written in a-z) is not repeated here; the API still rejects it.
export const MIN_WORDS = 5;
export const MAX_CHARS = 5000;
const MIN_ENGLISH_LETTER_SHARE = 0.95;

// Returns '' when the text is valid, otherwise a message the user can read.
export function validateText(value) {
  const text = String(value || '').trim();
  if (!text) return 'Please enter a text to check.';
  if (text.length > MAX_CHARS) {
    return `Text must be at most ${MAX_CHARS.toLocaleString()} characters (got ${text.length.toLocaleString()}).`;
  }
  if (text.split(/\s+/).length < MIN_WORDS) return `Text must contain at least ${MIN_WORDS} words.`;
  const letters = [...text].filter((c) => /\p{L}/u.test(c));
  const english = letters.filter((c) => /[a-z]/i.test(c)).length;
  if (!letters.length || english / letters.length < MIN_ENGLISH_LETTER_SHARE) return 'Only English text is supported.';
  return '';
}
