
// import prisma from "../config/database.js";
// import { parseEmlFile } from "../services/email/email-parser.service.js";
import prisma from "../src/config/database"
import {parseEmlFile} from "../src/services/email/email-parser.service"
async function testEmailParser() {
  try {
    // Get the most recently uploaded email.
    const email = await prisma.email.findFirst({
      orderBy: {
        createdAt: "desc",
      },
    });

    if (!email) {
      throw new Error("No uploaded email found in the database.");
    }

    console.log("Testing email:", email.originalName);

    // Parse the EML file.
    const parsedEmail = await parseEmlFile(email.storagePath);

    console.log("\n--- EMAIL METADATA ---");
    console.log("Message ID:", parsedEmail.messageId);
    console.log("From:", parsedEmail.from);
    console.log("To:", parsedEmail.to);
    console.log("CC:", parsedEmail.cc);
    console.log("Subject:", parsedEmail.subject);
    console.log("Date:", parsedEmail.date);

    console.log("\n--- EMAIL BODY ---");
    console.log("Text body available:", Boolean(parsedEmail.text));
    console.log("Text body length:", parsedEmail.text?.length ?? 0);
    console.log("HTML body available:", Boolean(parsedEmail.html));

    console.log("\n--- ATTACHMENTS ---");
    console.log("Total attachments:", parsedEmail.attachments.length);

    parsedEmail.attachments.forEach((attachment, index) => {
      console.log(`Attachment ${index + 1}:`);
      console.log("Filename:", attachment.filename);
      console.log("Content type:", attachment.contentType);
      console.log("Size:", attachment.size);
    });
  } catch (error) {
    console.error("Email parsing test failed:", error);
  } finally {
    await prisma.$disconnect();
  }
}

testEmailParser();
