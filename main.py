import json
import time
import os
import random
import requests
import statistics
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any
from pathlib import Path
from datetime import datetime
import concurrent.futures
import re

@dataclass
class Problem:
    id: str
    question: str
    answer: str

@dataclass
class Result:
    experiment_id: int
    problem_id: str
    condition: str
    question: str
    model_response: str
    final_answer: str
    ground_truth: str
    accuracy: int
    response_time_ms: int
    token_count: int
    logical_terms_used: List[str]
    reasoning_steps: int

class MathExperiment:
    def __init__(self, ollama_url="http://localhost:11434", model="mistral", limit=None):
        self.ollama_url = ollama_url
        self.model = model
        self.session = requests.Session()
        self.all_results = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.limit = 1000000 if limit is None else limit
        
        self.control_system_prompt = "You are a helpful AI assistant. Answer math questions accurately and provide clear reasoning for your conclusions."
        
        self.logic_system_prompt = open("system_prompt.txt", "r", encoding="utf-8").read()

        self.logical_terms = [
            "modus ponens", "modus tollens", "syllogism", "implies", "therefore",
            "premise", "conclusion", "logical", "reasoning", "inference", "valid",
            "invalid", "contradiction", "consistent", "inconsistent", "deduction",
            "induction", "follows", "entails", "step", "calculation", "solve"
        ]

    def generate_problems(self) -> List[Problem]:
        problems = []

        data_path = "gsm8k.jsonl"
        with open(data_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                item = json.loads(line)
                problems.append(
                    Problem(
                        str(idx + 1),
                        item.get("question", ""),
                        item.get("answer", "")
                    )
                )
        return problems[:self.limit]

    def query_ollama(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 512,
                "repeat_penalty": 1.1
            }
        }
        
        start_time = time.time()
        response = self.session.post(f"{self.ollama_url}/api/chat", json=payload)
        end_time = time.time()
        
        if response.status_code != 200:
            raise Exception(f"Ollama request failed: {response.status_code}")
        
        result = response.json()
        response_time_ms = int((end_time - start_time) * 1000)
        
        return {
            "content": result["message"]["content"],
            "response_time_ms": response_time_ms
        }

    def extract_final_answer(self, response: str, ground_truth: str) -> str:
        response_lower = response.lower()
        
        pattern = r'####\s*(\d+(?:\.\d+)?)'
        match = re.search(pattern, response)
        if match:
            return match.group(1)
        
        numbers = re.findall(r'\b\d+(?:\.\d+)?\b', response)
        if numbers:
            return numbers[-1]
        
        return "Unknown"

    def count_logical_terms(self, response: str) -> List[str]:
        response_lower = response.lower()
        found_terms = []
        for term in self.logical_terms:
            if term in response_lower:
                found_terms.append(term)
        return found_terms

    def count_reasoning_steps(self, response: str) -> int:
        step_indicators = ["step", "first", "second", "third", "therefore", "thus", "hence", "so", "because", "since", "given that", "calculation", "solve"]
        response_lower = response.lower()
        return sum(1 for indicator in step_indicators if indicator in response_lower)

    def run_single_test(self, problem: Problem, condition: str, experiment_id: int) -> Result:
        if condition == "control":
            system_prompt = self.control_system_prompt
            user_prompt = f"Question: {problem.question}\n\nPlease solve this step-by-step and provide your final answer."
        else:
            system_prompt = self.logic_system_prompt
            user_prompt = f"Question: {problem.question}\n\nApply logical reasoning principles to solve this step-by-step."
        
        response = self.query_ollama(system_prompt, user_prompt)
        final_answer = self.extract_final_answer(response["content"], problem.answer)
        ground_truth = self.extract_final_answer(problem.answer, problem.answer)
        accuracy = 1 if final_answer == ground_truth else 0
        logical_terms = self.count_logical_terms(response["content"])
        reasoning_steps = self.count_reasoning_steps(response["content"])
        token_count = len(response["content"].split())
        
        return Result(
            experiment_id=experiment_id,
            problem_id=problem.id,
            condition=condition,
            question=problem.question,
            model_response=response["content"],
            final_answer=final_answer,
            ground_truth=ground_truth,
            accuracy=accuracy,
            response_time_ms=response["response_time_ms"],
            token_count=token_count,
            logical_terms_used=logical_terms,
            reasoning_steps=reasoning_steps
        )

    def run_single_experiment(self, experiment_id: int):
        problems = self.generate_problems()
        conditions = ["control", "logic_enhanced"]
        experiment_results = []
        
        print(f"Experiment {experiment_id}: Running {len(problems)} problems across {len(conditions)} conditions")
        
        for condition in conditions:
            print(f"  Testing {condition} condition")
            shuffled_problems = problems.copy()
            random.shuffle(shuffled_problems)
            
            for i, problem in enumerate(shuffled_problems):
                print(f"    Problem {i+1}/{len(shuffled_problems)}: {problem.id}")
                
                try:
                    result = self.run_single_test(problem, condition, experiment_id)
                    experiment_results.append(result)
                except Exception as e:
                    print(f"    Error on problem {problem.id}: {e}")
                    continue
        
        self.all_results.extend(experiment_results)
        return experiment_results

    def run_full_experiment(self, num_experiments: int):
        print(f"Running {num_experiments} complete experiments")
        print("="*60)
        
        for exp_id in range(1, num_experiments + 1):
            print(f"\nStarting Experiment {exp_id}/{num_experiments}")
            self.run_single_experiment(exp_id)
            
            if exp_id < num_experiments:
                print(f"Completed experiment {exp_id}. Waiting 2 seconds before next experiment...")

    def analyze_results(self):
        if not self.all_results:
            print("No results to analyze")
            return

        control_results = [r for r in self.all_results if r.condition == "control"]
        logic_results = [r for r in self.all_results if r.condition == "logic_enhanced"]
        
        if not control_results or not logic_results:
            print("Missing results for one or both conditions")
            return

        analysis = {
            "control_accuracy": statistics.mean([r.accuracy for r in control_results]),
            "logic_accuracy": statistics.mean([r.accuracy for r in logic_results]),
            "control_response_time": statistics.mean([r.response_time_ms for r in control_results]),
            "logic_response_time": statistics.mean([r.response_time_ms for r in logic_results]),
            "control_tokens": statistics.mean([r.token_count for r in control_results]),
            "logic_tokens": statistics.mean([r.token_count for r in logic_results]),
            "control_reasoning_steps": statistics.mean([r.reasoning_steps for r in control_results]),
            "logic_reasoning_steps": statistics.mean([r.reasoning_steps for r in logic_results]),
            "num_experiments": len(set([r.experiment_id for r in self.all_results])),
            "total_problems": len(control_results)
        }

        report = f"""
MATH REASONING EXPERIMENT RESULTS
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{"="*60}

EXPERIMENT CONFIGURATION:
- Model: {self.model}
- Number of experiments: {analysis['num_experiments']}
- Problems per condition: {analysis['total_problems']}
- Total test cases: {len(self.all_results)}

ACCURACY RESULTS:
- Control Accuracy: {analysis['control_accuracy']:.3f} ({analysis['control_accuracy']*100:.1f}%)
- Logic Enhanced Accuracy: {analysis['logic_accuracy']:.3f} ({analysis['logic_accuracy']*100:.1f}%)
- Improvement: {analysis['logic_accuracy'] - analysis['control_accuracy']:.3f} ({(analysis['logic_accuracy'] - analysis['control_accuracy'])*100:.1f} percentage points)

PERFORMANCE METRICS:
- Control Response Time: {analysis['control_response_time']:.1f}ms
- Logic Enhanced Response Time: {analysis['logic_response_time']:.1f}ms
- Control Token Count: {analysis['control_tokens']:.1f}
- Logic Enhanced Token Count: {analysis['logic_tokens']:.1f}
- Control Reasoning Steps: {analysis['control_reasoning_steps']:.1f}
- Logic Enhanced Reasoning Steps: {analysis['logic_reasoning_steps']:.1f}

STATISTICAL SIGNIFICANCE:
"""
        
        control_accuracies = [r.accuracy for r in control_results]
        logic_accuracies = [r.accuracy for r in logic_results]
        
        if len(control_accuracies) > 1 and len(logic_accuracies) > 1:
            control_std = statistics.stdev(control_accuracies)
            logic_std = statistics.stdev(logic_accuracies)
            report += f"- Control Std Dev: {control_std:.3f}\n"
            report += f"- Logic Enhanced Std Dev: {logic_std:.3f}\n"

        logic_term_usage = []
        for result in logic_results:
            logic_term_usage.extend(result.logical_terms_used)
        
        if logic_term_usage:
            report += f"\nLOGIC TERM USAGE:\n"
            term_counts = {}
            for term in logic_term_usage:
                term_counts[term] = term_counts.get(term, 0) + 1
            
            for term, count in sorted(term_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
                report += f"- {term}: {count} times\n"

        print(report)
        
        with open(f"experiment_report_{self.timestamp}.txt", 'w') as f:
            f.write(report)
        
        return analysis

    def create_visualizations(self, analysis):
        plt.style.use('default')
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Math Reasoning Experiment Results\n{analysis["num_experiments"]} experiments, {analysis["total_problems"]} problems per condition', fontsize=16)

        conditions = ['Control', 'Logic Enhanced']
        accuracies = [analysis['control_accuracy'], analysis['logic_accuracy']]
        colors = ['#FF6B6B', '#4ECDC4']
        
        bars1 = ax1.bar(conditions, accuracies, color=colors, alpha=0.8)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy Comparison')
        ax1.set_ylim(0, 1)
        for i, bar in enumerate(bars1):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.3f}', ha='center', va='bottom')

        response_times = [analysis['control_response_time'], analysis['logic_response_time']]
        bars2 = ax2.bar(conditions, response_times, color=colors, alpha=0.8)
        ax2.set_ylabel('Response Time (ms)')
        ax2.set_title('Response Time Comparison')
        for i, bar in enumerate(bars2):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + max(response_times)*0.01, f'{height:.0f}', ha='center', va='bottom')

        token_counts = [analysis['control_tokens'], analysis['logic_tokens']]
        bars3 = ax3.bar(conditions, token_counts, color=colors, alpha=0.8)
        ax3.set_ylabel('Token Count')
        ax3.set_title('Response Length Comparison')
        for i, bar in enumerate(bars3):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + max(token_counts)*0.01, f'{height:.0f}', ha='center', va='bottom')

        reasoning_steps = [analysis['control_reasoning_steps'], analysis['logic_reasoning_steps']]
        bars4 = ax4.bar(conditions, reasoning_steps, color=colors, alpha=0.8)
        ax4.set_ylabel('Reasoning Steps')
        ax4.set_title('Reasoning Steps Comparison')
        for i, bar in enumerate(bars4):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(reasoning_steps)*0.01, f'{height:.1f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(f'experiment_results_{self.timestamp}.png', dpi=300, bbox_inches='tight')
        plt.show()

        experiment_ids = sorted(set([r.experiment_id for r in self.all_results]))
        if len(experiment_ids) > 1:
            fig2, (ax5, ax6) = plt.subplots(1, 2, figsize=(15, 6))
            fig2.suptitle('Accuracy Across Experiments', fontsize=16)
            
            control_by_exp = []
            logic_by_exp = []
            
            for exp_id in experiment_ids:
                exp_control = [r.accuracy for r in self.all_results if r.experiment_id == exp_id and r.condition == "control"]
                exp_logic = [r.accuracy for r in self.all_results if r.experiment_id == exp_id and r.condition == "logic_enhanced"]
                
                if exp_control and exp_logic:
                    control_by_exp.append(statistics.mean(exp_control))
                    logic_by_exp.append(statistics.mean(exp_logic))
            
            ax5.plot(experiment_ids[:len(control_by_exp)], control_by_exp, 'o-', color='#FF6B6B', label='Control', linewidth=2, markersize=8)
            ax5.plot(experiment_ids[:len(logic_by_exp)], logic_by_exp, 'o-', color='#4ECDC4', label='Logic Enhanced', linewidth=2, markersize=8)
            ax5.set_xlabel('Experiment Number')
            ax5.set_ylabel('Accuracy')
            ax5.set_title('Accuracy Trend Across Experiments')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            ax5.set_ylim(0, 1)

            improvement_by_exp = [logic_by_exp[i] - control_by_exp[i] for i in range(len(control_by_exp))]
            bars = ax6.bar(experiment_ids[:len(improvement_by_exp)], improvement_by_exp, 
                          color=['green' if x > 0 else 'red' for x in improvement_by_exp], alpha=0.7)
            ax6.set_xlabel('Experiment Number')
            ax6.set_ylabel('Accuracy Improvement')
            ax6.set_title('Logic Enhancement Improvement by Experiment')
            ax6.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax6.grid(True, alpha=0.3)
            
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + (0.01 if height > 0 else -0.03), 
                        f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top')

            plt.tight_layout()
            plt.savefig(f'experiment_trends_{self.timestamp}.png', dpi=300, bbox_inches='tight')
            plt.show()

    def save_results(self):
        output_data = {
            "experiment_config": {
                "model": self.model,
                "ollama_url": self.ollama_url,
                "timestamp": self.timestamp,
                "control_system_prompt": self.control_system_prompt,
                "logic_system_prompt": self.logic_system_prompt
            },
            "results": [
                {
                    "experiment_id": r.experiment_id,
                    "problem_id": r.problem_id,
                    "condition": r.condition,
                    "question": r.question,
                    "model_response": r.model_response,
                    "final_answer": r.final_answer,
                    "ground_truth": r.ground_truth,
                    "accuracy": r.accuracy,
                    "response_time_ms": r.response_time_ms,
                    "token_count": r.token_count,
                    "logical_terms_used": r.logical_terms_used,
                    "reasoning_steps": r.reasoning_steps
                }
                for r in self.all_results
            ]
        }
        
        filename = f"experiment_data_{self.timestamp}.json"
        with open(filename, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"\nAll results saved to {filename}")

def main():
    experiment = MathExperiment(ollama_url="http://localhost:11434", model="mistral", limit=200)
    
    num_experiments = 3
    
    experiment.run_full_experiment(num_experiments)
    analysis = experiment.analyze_results()
    
    if analysis:
        experiment.create_visualizations(analysis)
    
    experiment.save_results()

if __name__ == "__main__":
    main()