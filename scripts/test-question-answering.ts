import { answerQuestion } from "../src/services/ai/question-answering.service.js";

async function testQuestionAnswering() {
  try {
    const result = await answerQuestion(
      "What is cloud computing?"
    );

    console.log("\nQuestion Answering Result:\n");
    console.log(JSON.stringify(result, null, 2));
  } catch (error) {
    console.error("Question answering failed:", error);
  }
}

testQuestionAnswering();