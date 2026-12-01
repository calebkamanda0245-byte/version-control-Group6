// Show today's date in a readable format.
const today = new Date();
const dateText = new Intl.DateTimeFormat("en-US", {
	weekday: "long",
	year: "numeric",
	month: "long",
	day: "numeric",
}).format(today);

console.log(`Today's date is ${dateText}.`);
