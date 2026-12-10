#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// 16x2 I2C LCD (Change 0x27 to 0x3F if needed)
LiquidCrystal_I2C lcd(0x27, 16, 2);

const int MQ135_PIN = A0;
const int BUZZER_PIN = 8;
const int RED_LED = 9;
const int GREEN_LED = 10;

const unsigned long SAMPLE_INTERVAL_MS = 1000;
const unsigned long WARMUP_DURATION_MS = 30000;
const unsigned long AI_TIMEOUT_MS = 15000;
const unsigned long BEEP_INTERVAL_MS = 5000;
const unsigned long BEEP_DURATION_MS = 150;
const int LOCAL_FALLBACK_THRESHOLD = 350;

unsigned long lastSampleMs = 0;
unsigned long lastAiCmdMs = 0;
unsigned long lastBeepMs = 0;

// States: 'W' = Warmup, 'L' = Local, 'F' = AI Fresh, 'R' = AI Ripe, 'S' = AI Spoiled
char currentState = 'W';
bool aiConnected = false;
char serialBuf[16];
byte serialIdx = 0;

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(RED_LED, LOW);
  digitalWrite(GREEN_LED, LOW);

  Serial.begin(9600);
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("SmartFresh MQ135");
  lcd.setCursor(0, 1);
  lcd.print("Warming Up...   ");

  Serial.println("timestamp_ms,raw_adc,mode");
}

void applyOutputs(char state, unsigned long now) {
  if (state == 'W') {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, LOW);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'F') {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, LOW);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'R') {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, HIGH);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'S') {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, HIGH);
    if (now - lastBeepMs >= BEEP_INTERVAL_MS) {
      lastBeepMs = now;
    }
    digitalWrite(BUZZER_PIN, (now - lastBeepMs < BEEP_DURATION_MS) ? HIGH : LOW);
  }
}

void updateLcd(int gasLevel, char state, unsigned long now) {
  char line1[17];
  snprintf(line1, sizeof(line1), "Gas:%-4d %-7s", gasLevel, aiConnected ? "[AI]" : "[LOCAL]");
  lcd.setCursor(0, 0);
  lcd.print(line1);

  lcd.setCursor(0, 1);
  if (state == 'W') {
    unsigned long rem = (WARMUP_DURATION_MS - now) / 1000;
    char line2[17];
    snprintf(line2, sizeof(line2), "Warming Up: %2lus ", rem);
    lcd.print(line2);
  } else if (state == 'F') {
    lcd.print(aiConnected ? "AI: FRESH       " : "Local: FRESH    ");
  } else if (state == 'R') {
    lcd.print(aiConnected ? "AI: RIPE/WATCH  " : "Local: WATCH    ");
  } else if (state == 'S') {
    lcd.print(aiConnected ? "AI: SPOILED!    " : "Local: HIGH GAS!");
  }
}

void handleSerialCommands(unsigned long now) {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialIdx > 0) {
        serialBuf[serialIdx] = '\0';
        char cmd = serialBuf[0];
        if (cmd == 'F' || cmd == 'R' || cmd == 'S') {
          currentState = cmd;
          aiConnected = true;
          lastAiCmdMs = now;
        } else if (cmd == 'L') {
          aiConnected = false;
        }
        serialIdx = 0;
      }
    } else if (serialIdx < sizeof(serialBuf) - 1) {
      serialBuf[serialIdx++] = c;
    }
  }
}

const char* modeLabel(char state) {
  if (state == 'W') return "WARMUP";
  if (aiConnected) {
    if (state == 'F') return "AI_FRESH";
    if (state == 'R') return "AI_RIPE";
    if (state == 'S') return "AI_SPOILED";
  }
  return "LOCAL";
}

void loop() {
  unsigned long now = millis();
  handleSerialCommands(now);

  if (aiConnected && (now - lastAiCmdMs > AI_TIMEOUT_MS)) {
    aiConnected = false;
  }

  if (now - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = now;
    int gasLevel = analogRead(MQ135_PIN);

    if (now < WARMUP_DURATION_MS) {
      currentState = 'W';
    } else if (!aiConnected) {
      currentState = (gasLevel > LOCAL_FALLBACK_THRESHOLD) ? 'S' : 'F';
    }

    Serial.print(now);
    Serial.print(",");
    Serial.print(gasLevel);
    Serial.print(",");
    Serial.println(modeLabel(currentState));

    updateLcd(gasLevel, currentState, now);
  }

  applyOutputs(currentState, now);
}
