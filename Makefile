BUILD_DIR := build
TARGET := pao

all:
	cmake -S . -B $(BUILD_DIR)
	cmake --build $(BUILD_DIR)

run: all
	./$(BUILD_DIR)/$(TARGET)

clean:
	rm -rf $(BUILD_DIR)
