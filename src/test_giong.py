import pyttsx3

engine = pyttsx3.init()
print("Danh sách giọng đọc trên máy:")
for v in engine.getProperty("voices"):
    print("-", v.name)

engine.setProperty("volume", 1.0)
engine.say("Xin chào, đây là thử giọng nói")
engine.runAndWait()
print("Xong")   