#include <Wire.h>
#include <math.h>
#include <WiFiS3.h>
#include <WiFiUdp.h>

#define MPU6050_ADDR 0x68
#define BTN_PIN 3
#define DEBOUNCE_MS 60

// ---------- WiFi / UDP config ----------


const char* ssid = "XXXXXXXXXXX";
const char* password = "XXXXXXXXXXX";

// Replace with your laptop's LAN IP (ip a / ifconfig)
IPAddress DEST_IP(192, 168, 0, 000);
const unsigned int DEST_PORT = 5005;
const unsigned int LOCAL_UDP_PORT = 4210;

WiFiUDP udp;
const int LED_PIN = 7;

// runtime bias estimates
float aBiasX=0, aBiasY=0, aBiasZ=0;
float gBiasX=0, gBiasY=0, gBiasZ=0;

const float ACCEL_SCALE = 9.80665f / 16384.0f; // m/s² per LSB (±2g)
const float GYRO_SCALE  = 1.0f / 131.0f;       // °/s per LSB (±250°/s)

// button debounce state
int btnStable = HIGH;
int btnLastReading = HIGH;
unsigned long btnLastChangeMs = 0;

// TX state
bool transmitting = false;

// ---- helpers ----
void writeReg(uint8_t reg, uint8_t val){
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

void mpuInit() {
  writeReg(0x6B, 0x00);    // PWR_MGMT_1: clear sleep
  writeReg(0x1C, 0x00);    // ACCEL_CONFIG ±2g
  writeReg(0x1B, 0x00);    // GYRO_CONFIG  ±250 °/s
  writeReg(0x1A, 0x03);    // CONFIG DLPF 44 Hz
  writeReg(0x19, 0x09);    // SMPLRT_DIV=9 -> 100 Hz
  delay(200);
}

void quickCalibrate() {
  const int N = 500; // faster but still solid
  long AcXsum=0, AcYsum=0, AcZsum=0, GyXsum=0, GyYsum=0, GyZsum=0;

  for (int i=0; i<N; i++) {
    Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x3B);
    Wire.endTransmission(false);
    Wire.requestFrom(MPU6050_ADDR, 14, true);
    if (Wire.available() < 14) { i--; continue; }

    int16_t AcX = (Wire.read()<<8)|Wire.read();
    int16_t AcY = (Wire.read()<<8)|Wire.read();
    int16_t AcZ = (Wire.read()<<8)|Wire.read();
    int16_t Tmp = (Wire.read()<<8)|Wire.read(); (void)Tmp;
    int16_t GyX = (Wire.read()<<8)|Wire.read();
    int16_t GyY = (Wire.read()<<8)|Wire.read();
    int16_t GyZ = (Wire.read()<<8)|Wire.read();

    AcXsum+=AcX; AcYsum+=AcY; AcZsum+=AcZ;
    GyXsum+=GyX; GyYsum+=GyY; GyZsum+=GyZ;
    delayMicroseconds(5000); // ~200 Hz during calibration
  }

  aBiasX = (AcXsum/(float)N) * ACCEL_SCALE;
  aBiasY = (AcYsum/(float)N) * ACCEL_SCALE;
  aBiasZ = (AcZsum/(float)N) * ACCEL_SCALE - 9.80665f;

  gBiasX = (GyXsum/(float)N) * GYRO_SCALE;
  gBiasY = (GyYsum/(float)N) * GYRO_SCALE;
  gBiasZ = (GyZsum/(float)N) * GYRO_SCALE;

  Serial.println("Calibration done.");
  Serial.print("Accel bias (m/s^2): "); Serial.print(aBiasX,3); Serial.print(", ");
  Serial.print(aBiasY,3); Serial.print(", "); Serial.println(aBiasZ,3);
  Serial.print("Gyro bias (deg/s): ");  Serial.print(gBiasX,3); Serial.print(", ");
  Serial.print(gBiasY,3); Serial.print(", "); Serial.println(gBiasZ,3);
}

void sendUDP(float Ax,float Ay,float Az,float Gx,float Gy,float Gz,float Tc, unsigned long t_ms) {
  // CSV: t_ms,Ax,Ay,Az,Gx,Gy,Gz,Tc
  char buf[160];
  int n = snprintf(buf, sizeof(buf), "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                   t_ms, Ax, Ay, Az, Gx, Gy, Gz, Tc);
  if (n > 0) {
    udp.beginPacket(DEST_IP, DEST_PORT);
    udp.write((uint8_t*)buf, (size_t)n);
    udp.endPacket();
  }
}

void readAndPrintOnce() {
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, 14, true);
  if (Wire.available() < 14) return;

  int16_t AcXraw = (Wire.read()<<8)|Wire.read();
  int16_t AcYraw = (Wire.read()<<8)|Wire.read();
  int16_t AcZraw = (Wire.read()<<8)|Wire.read();
  int16_t Tmp    = (Wire.read()<<8)|Wire.read();
  int16_t GyXraw = (Wire.read()<<8)|Wire.read();
  int16_t GyYraw = (Wire.read()<<8)|Wire.read();
  int16_t GyZraw = (Wire.read()<<8)|Wire.read();

  float Ax = AcXraw * ACCEL_SCALE - aBiasX;
  float Ay = AcYraw * ACCEL_SCALE - aBiasY;
  float Az = AcZraw * ACCEL_SCALE - aBiasZ;

  float Gx = GyXraw * GYRO_SCALE - gBiasX;
  float Gy = GyYraw * GYRO_SCALE - gBiasY;
  float Gz = GyZraw * GYRO_SCALE - gBiasZ;

  float Tc = (Tmp / 340.0f) + 36.53f;
  float amag = sqrtf(Ax*Ax + Ay*Ay + Az*Az);

  // Serial stream (optional)
  Serial.print("Acc (m/s^2): ");
  Serial.print(Ax,2); Serial.print('\t');
  Serial.print(Ay,2); Serial.print('\t');
  Serial.print(Az,2);
  Serial.print(" | |a|: "); Serial.print(amag,2);
  Serial.print(" | Gyro (deg/s): ");
  Serial.print(Gx,2); Serial.print('\t');
  Serial.print(Gy,2); Serial.print('\t');
  Serial.print(Gz,2);
  Serial.print(" | Temp (C): ");
  Serial.println(Tc,2);

  // UDP out
  sendUDP(Ax, Ay, Az, Gx, Gy, Gz, Tc, millis());
}

void handleButton() {
  int reading = digitalRead(BTN_PIN);

  if (reading != btnLastReading) btnLastChangeMs = millis();
  if ((millis() - btnLastChangeMs) > DEBOUNCE_MS) {
    if (reading != btnStable) {
      btnStable = reading;
      if (btnStable == LOW) {
        transmitting = !transmitting;
        digitalWrite(LED_BUILTIN, transmitting ? HIGH : LOW);
        if (transmitting) {
          Serial.println("\n--- START: recalibrating & transmitting ---");
          quickCalibrate();
          // Send header once at start (nice for CSV logs)
          const char* header = "t_ms,Ax,Ay,Az,Gx,Gy,Gz,Tc\n";
          udp.beginPacket(DEST_IP, DEST_PORT); udp.write((const uint8_t*)header, strlen(header)); udp.endPacket();
        } else {
          Serial.println("\n--- STOP: transmission halted ---");
        }
      }
    }
  }
  btnLastReading = reading;
}

void wifi_connect(){
  Serial.println("Connecting to WiFi network...");
  WiFi.begin(ssid, password);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("Connected to WiFi!");
    Serial.print("SSID: "); Serial.println(WiFi.SSID());
    Serial.print("IP Address: "); Serial.println(WiFi.localIP());
    udp.begin(LOCAL_UDP_PORT); // start UDP socket
  } else {
    Serial.println("Failed to connect to WiFi.");
  }
}

unsigned long lastWifiPrint = 0;
void check_wifi_connection(){
  if (WiFi.status() != WL_CONNECTED) {
    digitalWrite(LED_PIN, LOW);
    if (millis() - lastWifiPrint > 2000) {
      Serial.println("WiFi lost, reconnecting...");
      lastWifiPrint = millis();
    }
    WiFi.begin(ssid, password);
  } else {
    digitalWrite(LED_PIN, HIGH);
  }
}

void setup() {
  pinMode(BTN_PIN, INPUT_PULLUP);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);

  digitalWrite(LED_PIN, HIGH);  // should light if wired anode->D7->res->GND
  delay(2000);
  digitalWrite(LED_PIN, LOW);   // should turn off
  delay(500);

  digitalWrite(LED_BUILTIN, LOW);
  digitalWrite(LED_PIN, LOW);

  Serial.begin(9600);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) { /* wait up to 3 s for monitor */ }
  Serial.println("\nBooting...");

  Wire.begin();            // UNO R4 WiFi: SDA=A4, SCL=A5
  Wire.setClock(400000);   // faster I2C

  wifi_connect();
  mpuInit();
  quickCalibrate();
  Serial.println("Ready. Press D3 to START/STOP.");
}

void loop() {
  handleButton();
  check_wifi_connection();

  if (transmitting) {
    readAndPrintOnce();
    delay(10); // ~10 Hz UDP + Serial
  } else {
    delay(10);
  }
}
