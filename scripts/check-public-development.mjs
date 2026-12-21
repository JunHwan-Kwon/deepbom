import { checkPublicDevelopment } from "./public-development.mjs";
const result = await checkPublicDevelopment(process.cwd());
console.log("Public development contract passed: " + result.distribution + " tree, "
  + result.files + " files; editable sources, package commands and shared check plan.");
