
import { simpleParser } from "mailparser";
import { readFile } from "node:fs/promises";

export interface ParsedEmail {
  messageId: string | undefined;
  from: string | undefined;
  to: string[];
  cc: string[];
  subject: string | undefined;
  date: Date | undefined;
  text: string | undefined;
  html: string | false | undefined;
  attachments: {
    filename: string | undefined;
    contentType: string;
    size: number;
    content: Buffer;
  }[];
}

export async function parseEmlFile(
  filePath: string
): Promise<ParsedEmail> {
  // 1. Read the EML file from quarantine.
  const emlBuffer = await readFile(filePath);

  // 2. Parse the email MIME structure.
  const parsed = await simpleParser(emlBuffer);

  // 3. Convert parsed email data into our application format.
  return {
    messageId: parsed.messageId,
    from: parsed.from?.text,
    to: parsed.to
      ? (Array.isArray(parsed.to) ? parsed.to : [parsed.to])
          .flatMap((address) => address.value.map((item) => item.address ?? ""))
          .filter(Boolean)
      : [],
    cc: parsed.cc
      ? (Array.isArray(parsed.cc) ? parsed.cc : [parsed.cc])
          .flatMap((address) => address.value.map((item) => item.address ?? ""))
          .filter(Boolean)
      : [],
    subject: parsed.subject,
    date: parsed.date,
    text: parsed.text,
    html: parsed.html,
    attachments: parsed.attachments.map((attachment) => ({
      filename: attachment.filename,
      contentType: attachment.contentType,
      size: attachment.size,
      content: attachment.content,
    })),
  };
}
