<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Timer</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <main class="timer-card">
        <h1>Timer</h1>
        <div class="time-display" id="timeDisplay" aria-live="polite">05:00</div>

        <label class="minutes-label" for="minutes">
            Minutes
            <input id="minutes" type="number" min="1" max="99" value="5">
        </label>

        <div class="controls">
            <button id="startButton" type="button">Start</button>
            <button id="pauseButton" type="button" disabled>Pause</button>
            <button id="resetButton" type="button">Reset</button>
        </div>
    </main>

    <script src="script.js"></script>
</body>
</html>