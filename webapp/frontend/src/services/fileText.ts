//read a picked .txt, .docx or .pdf file into plain text for a text field
export const MAX_FILE_BYTES = 10 * 1024 * 1024;

export class FileLoadError extends Error {}

async function readDocx(file: File): Promise<string> {
  //the browser bundle of mammoth, its default entry is for Node and rejects arrayBuffer
  const { default: mammoth } = await import('mammoth/mammoth.browser.js');
  const result = await mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() });
  return result.value;
}

async function readPdf(file: File): Promise<string> {
  const { extractText, getDocumentProxy } = await import('unpdf');
  const pdf = await getDocumentProxy(new Uint8Array(await file.arrayBuffer()));
  const { text } = await extractText(pdf, { mergePages: true });
  //join the words split at a line end
  return text.replaceAll('-\n', '');
}

const READERS: Record<string, (file: File) => Promise<string>> = {
  txt: (file) => file.text(),
  docx: readDocx,
  pdf: readPdf,
};

export async function readTextFile(file: File, maxChars: number): Promise<string> {
  const extension = file.name.toLowerCase().split('.').pop() ?? '';
  const reader = READERS[extension];
  if (reader === undefined) {
    throw new FileLoadError('Only .txt, .docx and .pdf files can be loaded.');
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new FileLoadError('The file is larger than 10 MB.');
  }
  let text: string;
  try {
    text = (await reader(file)).trim();
  } catch {
    throw new FileLoadError('The file could not be read. Save it as .txt or paste the text.');
  }
  if (text.length === 0) {
    throw new FileLoadError('No text found. A scanned PDF has no text layer - paste the text instead.');
  }
  if (text.length > maxChars) {
    throw new FileLoadError(`The file has ${text.length.toLocaleString('en-US')} characters, the maximum is ${maxChars.toLocaleString('en-US')}.`);
  }
  return text;
}