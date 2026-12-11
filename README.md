## Machine Learning Security 

**Academic Year 2026-2027**
> The course will start on October 1, 2026. 
> [Teams link.](https://teams.microsoft.com/l/team/19%3aH_NJm6PY9cIXGkZs5jclOdZ8NHA_Ce2Xvalcz1FgWsU1%40thread.tacv2/conversations?groupId=87461e8f-9ff0-41be-be67-2c3a70ca6e9a&tenantId=6bfa74cc-fe34-4d57-97d3-97fd6e0edee1)

**Instructors:** Prof. Battista Biggio

**Teaching Assistants:** Dr. Maura Pintor, Dr. Ambra Demontis, Dr. Angelo Sotgiu, Dr. Fabio Brau

**MSc in Computer Engineering, Cybersecurity and Artificial Intelligence (Univ. Cagliari)**

**National PhD Program in Artificial Intelligence**

**PhD Program in Electronic and Computer Engineering (Univ. Cagliari)**

**GitHub repository for course material:** [https://github.com/unica-mlsec/mlsec](https://github.com/unica-mlsec/mlsec)

**Lectures**
- Thursday, 9.30-11.30, I_2C (ex R), building I
- Friday, 10.30-13.30, room D, building B


**Course objectives and outcome**

_Objectives_

The objective of this course is to provide students 
with the fundamental elements of machine learning security in the context of different application domains. 
The main concepts and methods of adversarial machine 
learning are presented, from threat modeling to attacks and defenses, 
as well as basic methods to properly evaluate the adversarial robustness 
of a machine learning model against different attacks.
 
_Outcome_

An understanding of fundamental concepts and methods of machine-learning security and its applications. 
An ability to analyse and evaluate attacks and defenses in the context of application-specific domains. 
An ability to design and evaluate robust machine learning models with Python and test them on benchmark data sets.

**Course Grading**

- Reading group exercise / oral examination (2/3 of the final mark)
- Python project (1/3 of the final mark)



**Course materials (2025/2026)**

1. [Introduction to the course](slides/01-MLSec-Course-Introduction.pdf)
2. [Threat modeling and attacks on AI/ML models](slides/02-MLSec-Threat-Modeling.pdf)
3. [Evasion Attacks](slides/03-Evasion-Attacks.pdf)
4. [Certified Defenses (Guest Lecture by Dr. Fabio Brau)](slides/04-Certifiable-Robustness.pdf)
5. [Poisoning Attacks and Defenses (updated Nov. 12, 2026)](slides/05-Poisoning-Attacks.pdf)
6. [Privacy Attacks and Defenses (updated on Dec. 4, 2026)](slides/06-Privacy.pdf)
7. [Explainable AI/ML (updated on Dec. 4, 2026)](slides/07-xAI.pdf)
8. [LLM Security (updated on Nov. 27, 2026)](slides/08-LLM-security.pdf)
9. [AI Agents (Guest Lecture by Dr. Maura Pintor)](slides/09-AI-agents.pdf)

**Hands-on tutorials**

Machine learning:
- [Train DNNs with SecML-Torch](https://secml-torch.readthedocs.io/en/latest/tutorials/01-introduction.html)
- [Import Pre-trained Models](https://secml-torch.readthedocs.io/en/latest/tutorials/02-introduction.html)

Evasion attacks:
- [Targeted vs. Untargeted PGD attacks](https://secml-torch.readthedocs.io/en/latest/tutorials/03-evasion-attacks-introduction.html)
- [PGD Attack with TensorBoard Tracking](https://secml-torch.readthedocs.io/en/latest/tutorials/04-pgd-tensorboard-tracking.html)
- [Restarts and Ensembles: Evaluating Robustness with Multiple PGD Runs](https://secml-torch.readthedocs.io/en/latest/tutorials/05-multiple-random-inits.html)
- [Defeating Zero Gradients: Using PGD with a Different Loss](https://secml-torch.readthedocs.io/en/latest/tutorials/06-pgd-with-custom-loss.html)
- [Defeating Noisy Gradients: Using PGD with Expectation over Transformation (EoT)](https://secml-torch.readthedocs.io/en/latest/tutorials/07-adaptive-attacks.html)
- [Adversarial Patch Attacks](https://secml-torch.readthedocs.io/en/latest/tutorials/08-patch-attacks-introduction.html)

Other tutorials:
- [Poisoning attacks](labs/06_poisoning_attacks.ipynb)
- [Explainability](labs/07_explainability.ipynb)
- [Privacy attacks](labs/08_privacy_attacks.ipynb)

AI agents:
- [Benchmarking agents](labs/agentdojo/agentdojo_demo.ipynb)




