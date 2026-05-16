import os
import shutil
import assignments as asg


def safe_clean_cache(path, project_root):
    if not path.startswith(project_root):
        print(f"Warning: Skipping cache cleanup, path outside project root: {path}")
        return
    rel_path = os.path.relpath(path, project_root)
    if ".." in rel_path or rel_path.startswith(os.sep):
        print(f"Warning: Skipping cache cleanup, unsafe path: {path}")
        return
    allowed_names = {"__pycache__"}
    if os.path.basename(path) not in allowed_names:
        print(f"Warning: Skipping cache cleanup, not a cache directory: {path}")
        return
    if os.path.exists(path) and os.path.isdir(path):
        try:
            shutil.rmtree(path)
            print(f"Cache cleaned: {rel_path}")
        except Exception as e:
            print(f"Warning: Failed to clean cache {rel_path}: {e}")


def get_int_input(prompt):
    while True:
        try:
            return int(input(prompt))
        except ValueError:
            print("Error: Please enter a valid number.")


def main():
    current_directory = os.getcwd()
    try:
        valid_assignments = asg.get_valid_assignments()
        assignment_to_run = get_int_input(
            f"Enter number of the assignment to run (valid: {', '.join(map(str, valid_assignments))}): "
        )

        valid_problems = asg.get_valid_problems(assignment_to_run)
        problem_prompt = (
            f"Enter number of problem to run (valid: {', '.join(map(str, valid_problems))}): "
            if valid_problems
            else "Enter number of problem to run: "
        )
        problem_to_run = get_int_input(problem_prompt)

        success = asg.run_problem(current_directory, assignment_to_run, problem_to_run)

        if success and problem_to_run in [3, 4, 5]:
            safe_clean_cache(os.path.join(current_directory, "utils", "__pycache__"), current_directory)

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    finally:
        safe_clean_cache(os.path.join(current_directory, "__pycache__"), current_directory)


if __name__ == "__main__":
    main()
