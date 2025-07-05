# === Build configuration ===
BUILD_MODE ?= release
HISTORY    ?= 0

ifeq ($(BUILD_MODE),debug)
    CXXFLAGS_OPT := -g -O0
else ifeq ($(BUILD_MODE),release)
    CXXFLAGS_OPT := -O3 -DNDEBUG -march=native -DARMA_NO_DEBUG -DUNIT_TESTING
else
    $(error Unknown BUILD_MODE: $(BUILD_MODE))
endif

ifeq ($(HISTORY),1)
    DEFINES := -DHISTORY_ENABLED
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

# === Test sources ===
TEST_SOURCES := $(wildcard $(TEST_DIR)/*.cpp)
TEST_OBJECTS := $(patsubst $(TEST_DIR)/%.cpp,$(BUILD_DIR)/%.test.o,$(TEST_SOURCES))
TEST_EXEC := $(BIN_DIR)/tests

# === Experiments ===
EXP_SOURCES := $(wildcard $(EXP_DIR)/main_*.cpp)
EXP_BINS := $(patsubst $(EXP_DIR)/main_%.cpp,$(BIN_DIR)/experiment_%,$(EXP_SOURCES))

# === Rules ===
all: $(TARGET)

$(TARGET): $(OBJECTS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# === Tests ===
tests: $(TEST_EXEC)
	@echo "Running Catch2 tests... $(if $(TAG),[Tag: $(TAG)],[All tests])"
	@$(TEST_EXEC) $(if $(TAG),"[$(TAG)]",) -s

$(TEST_EXEC): $(TEST_OBJECTS) $(filter-out $(BUILD_DIR)/main.o, $(OBJECTS)) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)

$(BUILD_DIR)/%.test.o: $(TEST_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DUNIT_TESTING -c $< -o $@

# === Experiments ===
experiments: $(EXP_BINS)

$(BIN_DIR)/experiment_%: $(EXP_DIR)/main_%.cpp $(filter-out $(SRC_DIR)/main.cpp, $(SOURCES)) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)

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

.PHONY: all clean tests experiments run_exp build_exp