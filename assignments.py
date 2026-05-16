import os
import runpy


TASK_MAP = {
    1: {
        2: "assignment1/Problem2/problem2numericalanalysis_report1.py",
        3: "assignment1/Problem3/problem3numericalanalysis_report1.py",
        4: "assignment1/Problem4/problem4numericalanalysis_report1.py",
    },
    2: {
        1: "assignment2/Problem1/problem1numericalanalysis_report2.py",
        2: "assignment2/Problem2/problem2numericalanalysis_report2.py",
        3: "assignment2/Problem3/problem3numericalanalysis_report2.py",
        4: "assignment2/Problem4/problem4numericalanalysis_report2.py",
        5: "assignment2/Problem5/problem5numericalanalysis_report2.py",
    },
}


def get_valid_assignments():
    return sorted(TASK_MAP.keys())


def get_valid_problems(assignment_num):
    return sorted(TASK_MAP.get(assignment_num, {}).keys())


def run_script(script_path):
    if not os.path.exists(script_path):
        print(f"Error: Script not found: {script_path}")
        print("Unsuccessfully executed")
        return False
    if not os.path.isfile(script_path):
        print(f"Error: Path is not a file: {script_path}")
        print("Unsuccessfully executed")
        return False
    try:
        runpy.run_path(script_path)
        print("Successfully executed")
        return True
    except Exception as e:
        print(f"Error executing script: {e}")
        print("Unsuccessfully executed")
        return False


def run_problem(current_directory, assignment_num, problem_num):
    if assignment_num not in TASK_MAP:
        print(f"That is not a valid assignment. Valid assignments: {get_valid_assignments()}")
        print("Unsuccessfully executed")
        return False
    
    problems = TASK_MAP[assignment_num]
    if problem_num not in problems:
        print(f"That is not a valid problem for assignment {assignment_num}. Valid problems: {get_valid_problems(assignment_num)}")
        print("Unsuccessfully executed")
        return False
    
    script_rel_path = problems[problem_num]
    script_path = os.path.join(current_directory, script_rel_path)
    return run_script(script_path)


def problems_assignment_1(current_directory, problem_to_run):
    return run_problem(current_directory, 1, problem_to_run)


def problems_assignment_2(current_directory, problem_to_run):
    return run_problem(current_directory, 2, problem_to_run)
