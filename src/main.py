import os

print("📦 Waste Classification - CNN Model")
print("1. Train model")
print("2. Predict image")
choice = input("Enter option (1/2): ")

if choice == "1":
    os.system("python3 train.py")
elif choice == "2":
    os.system("python3 predict.py")
else:
    print("❌ Invalid option.")
