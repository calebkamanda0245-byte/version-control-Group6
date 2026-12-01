const timeDisplay = document.querySelector("#timeDisplay");
const minutesInput = document.querySelector("#minutes");
const startButton = document.querySelector("#startButton");
const pauseButton = document.querySelector("#pauseButton");
const resetButton = document.querySelector("#resetButton");

let remainingSeconds = 5 * 60;
let intervalId = null;

function updateDisplay() {
	const minutes = Math.floor(remainingSeconds / 60);
	const seconds = remainingSeconds % 60;
	timeDisplay.textContent =
		`${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function setRunning(running) {
	startButton.disabled = running;
	pauseButton.disabled = !running;
	minutesInput.disabled = running;
}

function startTimer() {
	if (intervalId !== null) return;

	if (remainingSeconds === 0) {
		resetTimer();
	}

	setRunning(true);
	intervalId = window.setInterval(() => {
		remainingSeconds -= 1;
		updateDisplay();

		if (remainingSeconds === 0) {
			window.clearInterval(intervalId);
			intervalId = null;
			setRunning(false);
		}
	}, 1000);
}

function pauseTimer() {
	window.clearInterval(intervalId);
	intervalId = null;
	setRunning(false);
}

function resetTimer() {
	window.clearInterval(intervalId);
	intervalId = null;

	const minutes = Math.max(1, Math.min(99, Number(minutesInput.value) || 5));
	minutesInput.value = minutes;
	remainingSeconds = minutes * 60;
	updateDisplay();
	setRunning(false);
}

minutesInput.addEventListener("change", resetTimer);
startButton.addEventListener("click", startTimer);
pauseButton.addEventListener("click", pauseTimer);
resetButton.addEventListener("click", resetTimer);

updateDisplay();
