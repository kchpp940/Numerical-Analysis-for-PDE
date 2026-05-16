import runpy
import os
import _init_path

PROJECT_ROOT = _init_path.PROJECT_ROOT

def problems_assignment_1(problem_to_run):
    if problem_to_run == 2:
        script_path = os.path.join(PROJECT_ROOT, "assignment1", "Problem2", "problem2numericalanalysis_report1.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 3:
        script_path = os.path.join(PROJECT_ROOT, "assignment1", "Problem3", "problem3numericalanalysis_report1.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 4:
        script_path = os.path.join(PROJECT_ROOT, "assignment1", "Problem4", "problem4numericalanalysis_report1.py")
        runpy.run_path(script_path)
        print("successfully executed")
    else:
        print("That is not a valid problem to be run.Please try again")
        print("Unsuccessfully executed")

def problems_assignment_2(problem_to_run):
    if problem_to_run == 1:
        script_path = os.path.join(PROJECT_ROOT, "assignment2", "Problem1", "problem1numericalanalysis_report2.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 2:
        script_path = os.path.join(PROJECT_ROOT, "assignment2", "Problem2", "problem2numericalanalysis_report2.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 3:
        script_path = os.path.join(PROJECT_ROOT, "assignment2", "Problem3", "problem3numericalanalysis_report2.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 4:
        script_path = os.path.join(PROJECT_ROOT, "assignment2", "Problem4", "problem4numericalanalysis_report2.py")
        runpy.run_path(script_path)
        print("successfully executed")
    elif problem_to_run == 5:
        script_path = os.path.join(PROJECT_ROOT, "assignment2", "Problem5", "problem5numericalanalysis_report2.py")
        runpy.run_path(script_path)
        print("successfully executed")
    else:
        print("That is not a valid problem to be run.Please try again")
        print("Unsuccessfully executed")
