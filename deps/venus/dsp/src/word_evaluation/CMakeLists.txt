FILE(GLOB SRCS
    word_evaluation.c
)

target_sources(${PROJECT_NAME} PRIVATE ${SRCS})