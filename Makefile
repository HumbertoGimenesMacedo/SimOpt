# === Build configuration ===
BUILD_MODE ?= release
HISTORY    ?= 1

ifeq ($(BUILD_MODE),debug)
    CXXFLAGS_OPT := -g -O0
else ifeq ($(BUILD_MODE),release)
    CXXFLAGS_OPT := -O3 -DNDEBUG -march=native -DARMA_NO_DEBUG -DUNIT_TESTING
else
    $(error Unknown BUILD_MODE: $(BUILD_MODE))
endif

ifeq ($(HISTORY),1)
    DEFINES := -DHISTORY
endif

# === Compiler and flags ===
CXX := g++
INCLUDES := -Iinclude
PETSC_CFLAGS := $(shell pkg-config --cflags petsc)
PETSC_LIBS   := $(shell pkg-config --libs petsc)
CXXFLAGS := -Wall -Wextra -std=c++17 $(CXXFLAGS_OPT) $(DEFINES) $(INCLUDES) $(PETSC_CFLAGS)
LIBS := -larmadillo -lboost_iostreams -lboost_system -lblas $(PETSC_LIBS)

# === Directories ===
SRC_DIR := src
TEST_DIR := test
EXP_DIR := experiments
BUILD_DIR := build
BIN_DIR := bin

# === Main sources ===
SOURCES := $(wildcard $(SRC_DIR)/*.cpp)
OBJECTS := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(SOURCES))
TARGET := $(BIN_DIR)/main

# === Tests ===
TEST_MAIN := $(BUILD_DIR)/test_main.test.o
TEST_EXEC := $(BIN_DIR)/test_exec

# === Experiments ===
EXP_SOURCES := $(wildcard $(EXP_DIR)/main_*.cpp)
EXP_BINS := $(patsubst $(EXP_DIR)/main_%.cpp,$(BIN_DIR)/experiment_%,$(EXP_SOURCES))

# === Default rule ===
all: $(TARGET)

# === Build main target ===
$(TARGET): $(OBJECTS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# === Build test main file ===
$(TEST_MAIN): $(TEST_DIR)/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DUNIT_TESTING -c $< -o $@

# === Build individual test file ===
$(BUILD_DIR)/%.test.o: $(TEST_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DUNIT_TESTING -c $< -o $@

# === Run test for single file with optional TAG ===
test: $(TEST_MAIN) $(BUILD_DIR)/$(FILE).test.o $(filter-out $(BUILD_DIR)/main.o, $(OBJECTS)) | $(BIN_DIR)
	@echo "🔍 Building test: $(FILE).cpp"
	$(CXX) $(CXXFLAGS) $^ -o $(TEST_EXEC) $(LIBS)
	@echo "🚀 Running test with $(if $(TAG),tag '$(TAG)',all tags)"
	@$(TEST_EXEC) $(if $(TAG),"[${TAG}]",) -s

# === Experiments ===
experiments: $(EXP_BINS)

# Link each experiment using prebuilt OBJECTS (except main.o) + experiment-specific main
$(BIN_DIR)/experiment_%: $(BUILD_DIR)/experiment_main_%.o $(filter-out $(BUILD_DIR)/main.o, $(OBJECTS)) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)

# Compile each experiment main separately to object
$(BUILD_DIR)/experiment_main_%.o: $(EXP_DIR)/main_%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build_exp: $(BIN_DIR)/experiment_$(NAME)
	@echo "✅ Experiment '$(NAME)' built successfully."

run_exp: build_exp
	@echo "🚀 Running experiment: $(NAME)"
	@./$(BIN_DIR)/experiment_$(NAME)

# === Directories ===
$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

# === Clean ===
clean:
	@rm -rf $(BUILD_DIR) $(BIN_DIR)

.PHONY: all clean test experiments run_exp build_exp
