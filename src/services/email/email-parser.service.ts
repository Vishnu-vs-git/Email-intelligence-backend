import { readFile } from "node:fs/promises";
import { simpleParser, type AddressObject } from "mailparser";

export interface ParsedMimeStructure {
  topLevelHeaders: string[];
  hasTextBody: boolean;
  hasHtmlBody: boolean;
  attachmentCount: number;
  attachments: Array<{
    attachmentIndex: number;
    filename: string | null;
    contentType: string;
    contentDisposition: string | null;
    contentId: string | null;
    size: number;
  }>;
}

export interface ParsedEmailAttachment {
  attachmentIndex: number;
  filename: string | undefined;
  contentType: string;
  contentDisposition: string | undefined;
  contentId: string | undefined;
  size: number;
  content: Buffer;
}

export interface ParsedEmail {
  messageId: string | undefined;
  from: string | undefined;
  to: string[];
  cc: string[];
  bcc: string[];
  subject: string | undefined;
  date: Date | undefined;
  text: string | undefined;
  html: string | false | undefined;
  mimeStructure: ParsedMimeStructure;
  attachments: ParsedEmailAttachment[];
}

function extractAddresses(
  field: AddressObject | AddressObject[] | undefined
): string[] {
  if (!field) return [];
  const items = Array.isArray(field) ? field : [field];
  return items
    .flatMap((address) =>
      address.value.map((item) => item.address || item.name || "")
    )
    .map((addr) => addr.trim())
    .filter(Boolean);
}

export async function parseEmlFile(filePath: string): Promise<ParsedEmail> {
  const emlBuffer = await readFile(filePath);
  const parsed = await simpleParser(emlBuffer);

  const attachments: ParsedEmailAttachment[] = parsed.attachments.map(
    (attachment, index) => ({
      attachmentIndex: index,
      filename: attachment.filename,
      contentType: attachment.contentType,
      contentDisposition: attachment.contentDisposition,
      contentId: attachment.cid,
      size: attachment.size,
      content: attachment.content,
    })
  );

  const mimeStructure: ParsedMimeStructure = {
    topLevelHeaders: Array.from(parsed.headers.keys()),
    hasTextBody: Boolean(parsed.text),
    hasHtmlBody: Boolean(parsed.html),
    attachmentCount: attachments.length,
    attachments: attachments.map((att) => ({
      attachmentIndex: att.attachmentIndex,
      filename: att.filename ?? null,
      contentType: att.contentType,
      contentDisposition: att.contentDisposition ?? null,
      contentId: att.contentId ?? null,
      size: att.size,
    })),
  };

  return {
    messageId: parsed.messageId,
    from: parsed.from?.text,
    to: extractAddresses(parsed.to),
    cc: extractAddresses(parsed.cc),
    bcc: extractAddresses(parsed.bcc),
    subject: parsed.subject,
    date: parsed.date,
    text: parsed.text,
    html: parsed.html,
    mimeStructure,
    attachments,
  };
}
