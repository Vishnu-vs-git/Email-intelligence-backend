import prisma from "../src/config/database.js";

async function checkEmailRecord() {
  try {
    const email = await prisma.email.findFirst({
      where: {
        originalName: "Financial_Review_Incoming_Email.eml",
      },
    });

    console.log("--- EMAIL DATABASE RECORD ---");
    console.log(email);
  } catch (error) {
    console.error(error);
  } finally {
    await prisma.$disconnect();
  }
}

checkEmailRecord();