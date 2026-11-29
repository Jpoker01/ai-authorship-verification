import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { readTextFile } from './fileText';

const TEST_FILES = new URL('../../test-files/', import.meta.url);
const MAX_CHARS = 100_000;

function loadFile(name: string): File {
  return new File([readFileSync(new URL(name, TEST_FILES))], name);
}

//public-domain text (Jane Austen, Emma), the same text in every format
const pastedText = readFileSync(new URL('sample.txt', TEST_FILES), 'utf-8');

describe('readTextFile', () => {
  it('reads a .txt file unchanged', async () => {
    const file = loadFile('sample.txt');
    const text = await readTextFile(file, MAX_CHARS);
    expect(text).toBe(pastedText);
  });

  it('reads the body of a .docx file without its header and footer', async () => {
    const file = loadFile('sample.docx');
    const text = await readTextFile(file, MAX_CHARS);
    expect(text).not.toContain('draft copy');
    //Word keeps paragraphs, so only the whitespace differs from the .txt
    expect(text.replace(/\s+/g, ' ')).toBe(pastedText.replace(/\s+/g, ' '));
  });

  it('reads the text layer of a .pdf file', async () => {
    const file = loadFile('sample.pdf');
    const text = await readTextFile(file, MAX_CHARS);
    expect(text).toContain('rather a poorer man than at first');
  });
});