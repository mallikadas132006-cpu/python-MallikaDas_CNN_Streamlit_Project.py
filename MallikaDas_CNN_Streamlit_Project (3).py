"""
AIML Minor Project 6: CNN Image Classification and Streamlit Application
Student : Mallika Das
Batch   : October Batch AI
Date    : 25 December 2026

Install :  pip install tensorflow streamlit matplotlib numpy pandas
Part A  :  python MallikaDas_CNN_Streamlit_Project.py        (trains the CNN)
Part B  :  streamlit run MallikaDas_CNN_Streamlit_Project.py (opens the app)

Dataset : MNIST (loaded through Keras)
References: TensorFlow/Keras and Streamlit documentation; AI assistance (Claude).
"""
import streamlit as st


# =====================================================================
# PART A : CNN IMAGE CLASSIFICATION (MNIST)
# =====================================================================
def run_cnn():
    # Imported here so that the Streamlit app does not have to load TensorFlow
    import numpy as np
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.utils.set_random_seed(42)   # makes results more repeatable

    # ---- Step 1: Load and understand the data ----
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    print("Training images:", x_train.shape)
    print("Testing images :", x_test.shape)
    print("Classes        :", np.unique(y_train))
    print("Pixel range    :", x_train.min(), "to", x_train.max())

    plt.figure(figsize=(8, 3.6))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=150)
    plt.show()

    # ---- Step 2: Preprocess images and labels ----
    # Scale pixels to 0-1 and add the channel dimension: (28, 28) -> (28, 28, 1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    # One-hot encoding: 3 -> [0,0,0,1,0,0,0,0,0,0]
    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

    # ---- Step 3: Create the CNN ----
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),   # finds edges and lines
        layers.MaxPooling2D((2, 2)),                    # shrinks the image
        layers.Conv2D(64, (3, 3), activation="relu"),   # finds bigger shapes
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),                               # 2D maps -> 1D list
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),                            # reduces overfitting
        layers.Dense(10, activation="softmax"),         # 10 probabilities
    ])
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    # ---- Step 4: Train (10% of training data is used for validation) ----
    history = model.fit(x_train, y_train_cat, epochs=5, batch_size=128,
                        validation_split=0.1, verbose=2)

    # ---- Step 5: Accuracy and loss graphs ----
    epochs = range(1, len(history.history["loss"]) + 1)
    plt.figure(figsize=(10, 3.5))
    for position, name in enumerate(["accuracy", "loss"], start=1):
        plt.subplot(1, 2, position)
        plt.plot(epochs, history.history[name], marker="o", label="Training")
        plt.plot(epochs, history.history["val_" + name], marker="o", label="Validation")
        plt.title("Model " + name)
        plt.xlabel("Epoch")
        plt.ylabel(name)
        plt.xticks(list(epochs))
        plt.legend()
    plt.tight_layout()
    plt.savefig("training_graphs.png", dpi=150)
    plt.show()

    # ---- Step 6: Evaluate on unseen test data ----
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}%")
    print(f"Test loss    : {test_loss:.4f}")

    # ---- Step 7: Actual vs predicted labels ----
    probabilities = model.predict(x_test, verbose=0)
    predicted = np.argmax(probabilities, axis=1)   # class with highest probability
    print("First 10 actual   :", y_test[:10].tolist())
    print("First 10 predicted:", predicted[:10].tolist())

    correct = np.where(predicted == y_test)[0]
    wrong = np.where(predicted != y_test)[0]
    print("Correct predictions:", len(correct))
    print("Wrong predictions  :", len(wrong))

    def show_predictions(indexes, title, filename):
        plt.figure(figsize=(9, 2.4))
        for position, i in enumerate(indexes[:5], start=1):
            plt.subplot(1, 5, position)
            plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
            confidence = probabilities[i][predicted[i]] * 100
            plt.title(f"Actual {y_test[i]}, Pred {predicted[i]}\n{confidence:.1f}%",
                      fontsize=9)
            plt.axis("off")
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        plt.show()

    show_predictions(correct, "Correct predictions", "correct_predictions.png")
    show_predictions(wrong, "Incorrect predictions", "wrong_predictions.png")

    print("\nAccuracy for each digit:")
    for digit in range(10):
        mask = y_test == digit
        print(f"  Digit {digit}: {np.mean(predicted[mask] == digit) * 100:.2f}%")


# =====================================================================
# PART B : STREAMLIT APP (STUDENT MARKS CALCULATOR)
# =====================================================================
SUBJECTS = ["Mathematics", "Python", "Machine Learning", "Statistics", "English"]
PASS_MARK = 40


def check_inputs(name, raw_marks):
    """Return (marks, errors). Marks are typed as text so we can check them."""
    errors = []
    marks = {}
    if name.strip() == "":
        errors.append("Please enter the student name.")
    elif any(ch.isdigit() for ch in name):
        errors.append("Name should not contain numbers.")

    for subject, text in raw_marks.items():
        if text.strip() == "":
            errors.append(f"{subject}: marks are empty.")
            continue
        try:
            value = float(text)
        except ValueError:
            errors.append(f"{subject}: '{text}' is not a number.")
            continue
        if not 0 <= value <= 100:
            errors.append(f"{subject}: marks must be between 0 and 100.")
            continue
        marks[subject] = value
    return marks, errors


def get_grade(percentage):
    if percentage >= 90:
        return "A+"
    if percentage >= 80:
        return "A"
    if percentage >= 70:
        return "B"
    if percentage >= 60:
        return "C"
    if percentage >= PASS_MARK:
        return "D"
    return "F"


def run_app():
    st.set_page_config(page_title="Student Marks Calculator", page_icon="🎓")
    st.title("🎓 Student Marks Calculator")
    st.write("Enter your name and marks (0 to 100) for each subject, "
             f"then click **Calculate**. Pass mark in each subject: {PASS_MARK}.")

    with st.form("marks_form"):
        name = st.text_input("Student name")
        raw_marks = {s: st.text_input(f"{s} marks") for s in SUBJECTS}
        submitted = st.form_submit_button("Calculate")

    if not submitted:
        return

    marks, errors = check_inputs(name, raw_marks)
    if errors:
        for message in errors:
            st.error(message)
        return

    total = sum(marks.values())
    percentage = total / len(SUBJECTS)
    failed = [s for s, m in marks.items() if m < PASS_MARK]
    grade = "F" if failed else get_grade(percentage)

    st.subheader(f"Result for {name.strip()}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total", f"{total:g} / {len(SUBJECTS) * 100}")
    col2.metric("Percentage", f"{percentage:.2f}%")
    col3.metric("Grade", grade)

    if failed:
        st.warning("Result: FAIL. Improve in: " + ", ".join(failed))
    else:
        st.success("Result: PASS. Well done!")

    st.bar_chart(marks)


# =====================================================================
# MAIN : choose which part to run
# =====================================================================
if st.runtime.exists():   # True only when started with "streamlit run"
    run_app()
else:                     # normal "python file.py"
    run_cnn()
