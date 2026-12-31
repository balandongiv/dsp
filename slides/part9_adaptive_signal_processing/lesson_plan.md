## **Part 9 — Adaptive Signal Processing**

[La scienza negli auricolari: cos'è e come funziona l'ANC delle cuffie?](https://images.openai.com/static-rsc-4/xmA9qXtMtLj3lfVEiNJyYL8ab5dcxJVJrQH61hz0nxmJ_zw7GKCD_36UPyccMe9HWnVGz2E0C_78NjVdvv_U5OzAtMgOgBLxEtOj8HVEEcgfqllm_aibDGjpgI0MOZqVhekpEMiWcogdRWhn-Gfse05eQG_9g29OcYFWK2OdTQY?purpose=inline)

[Оптимальная линейная фильтрация: от метода градиентного спуска до адаптивных фильтров / Хабр](https://images.openai.com/static-rsc-4/ev-a-VOSJj5vJ4gXly5Rsc4MQ7HFwF3u_CWzJG4EKi-wrmHWTFUB1GnCpQdRYYN09vdQ4N3Pr05cP745uvBHiqCIQ5UlkEccawKNyzsEj61vFkHUqySf5hYXWE90zxacBOGPTRR7w4cBCtDI8rY-5cgvD9qEg7Ve8MmcvQsRaDE?purpose=inline)

[The Science Behind How Automakers Pump Sound Through Speakers To Actually Make Cars Quieter - The Autopian](https://images.openai.com/static-rsc-4/m4CXCGEa5Oeq7zDWvm6xzlgE3YSnv7Li8QHLu1ZUL1CI9-p5qbsoXSh9Svzl0TUZsTo7NgCaX_uHwIaLFxdZSoSqVwMh66RhLCr7E2VjAivNZimpfGKH5xtNzytyRV5A4gHZZq6NkfFZLcPV46mLTuM_7OPx-8xkcqJpkQXBXds?purpose=inline)

[Frequency Domain Adaptive Noise Cancellation | DSP & Audio Processing - JimmySeto.com](https://images.openai.com/static-rsc-4/0W5B4zHAL92Re0hMLbQPCtOV2TYbeDBCguJGbsrhppqr4yt5LFSRmgEVoITiPLBayq8B7_zviQ7bLj5Q8CZArdBY7dHhOYTy0NbyFICwh3-8InARXFwf9zBO9FQDs6_TCu3ycB6FuuepBzmX9apWq-H2ngMBveBeLcjdgFwalIU?purpose=inline)

11

### **Learning outcomes**

1. Explain how adaptive filters automatically adjust their coefficients in response to changing signals.
2. Differentiate fixed digital filters, adaptive filters and Kalman estimators.
3. Evaluate adaptive filtering techniques for dynamic noise reduction and signal enhancement.

### **Detailed subtopics**

**9.1 Introduction to adaptive filtering**

- Fixed versus adaptive filters.
- Time-varying signal environments.
- limitations of fixed filter coefficients.
- Automatic coefficient adjustment.
- Feedback-based optimisation.

**9.2 Adaptive filter architecture**

- Input signal.
- Reference signal.
- Desired signal.
- Filter output.
- Error signal.
- Coefficient update mechanism.

**9.3 Optimisation principles**

- Estimation error.
- Mean squared error (MSE).
- Error minimisation.
- Gradient descent concept.
- Convergence.
- Step size and learning rate.

**9.4 Least Mean Squares (LMS) algorithm**

- Basic operating principle.
- Iterative coefficient adjustment.
- Step-size selection.
- Convergence speed.
- Stability and steady-state error.

**9.5 Other adaptive algorithms**

- Normalised Least Mean Squares (NLMS).
- Recursive Least Squares (RLS).
- Conceptual differences between LMS, NLMS and RLS.
- Accuracy versus computational cost.

**9.6 Adaptive noise cancellation**

- Primary and reference signals.
- Noise estimation.
- Noise subtraction.
- Reference signal selection.
- Changing noise environments.
- Limitations when noise and useful signals overlap.

**9.7 Adaptive filtering applications**

- Active noise cancellation.
- Acoustic echo cancellation.
- Communication interference suppression.
- Robotic sensor interference correction.
- Biomedical motion artefact removal.
- Adaptive monitoring of industrial machinery.

**9.8 Comparison with Kalman filtering**

- Adaptive coefficient estimation versus physical state estimation.
- Error-driven adaptation versus model-based prediction.
- Different system requirements and application scenarios.

### **Lesson plan**

| Duration    | Learning activity                            |
| ----------- | -------------------------------------------- |
| 15 min      | Problems involving changing noise conditions |
| 40 min      | Adaptive filter architecture                 |
| 45 min      | Error minimisation and LMS principles        |
| 40 min      | NLMS and RLS comparison                      |
| 40 min      | Adaptive noise cancellation demonstrations   |
| **180 min** |                                              |
