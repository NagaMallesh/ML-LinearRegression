import sys
from src.utils.model_generator import ModelGenerator

def main():
    """Main function to run the rent prediction application."""
    print("=" * 60)
    print("     ENHANCED RENT PREDICTION SYSTEM")
    print("     Linear Regression - Single & Multi Feature")
    print("=" * 60)
    
    generator = ModelGenerator()
    
    try:
        # Check command line arguments
        if len(sys.argv) > 1:
            mode = sys.argv[1].lower()
            if mode == '--interactive':
                print("Running in interactive mode...")
                generator.run_rent_prediction_demo()
            elif mode == '--single':
                print("Running single-feature regression...")
                generator.run_single_feature_demo()
            elif mode == '--multi':
                print("Running multi-feature regression...")
                generator.run_demo_mode()
            elif mode == '--compare':
                print("Running comparison: Single vs Multi feature...")
                generator.run_comparison_demo()
            elif mode == '--normal':
                print("Running Normal Equation algorithm demo...")
                generator.run_algorithm_demo('normal_equation')
            elif mode == '--gradient':
                print("Running Gradient Descent algorithm demo...")
                generator.run_algorithm_demo('gradient_descent')
            elif mode == '--algorithms':
                print("Running Algorithm comparison demo...")
                generator.run_algorithm_comparison()
            else:
                print(f"Unknown option: {mode}")
                show_help()
        else:
            # Default: Show menu and let user choose
            show_menu()
            choice = input("Choose an option (1-8): ").strip()
            
            if choice == '1':
                generator.run_single_feature_demo()
            elif choice == '2':
                generator.run_demo_mode()
            elif choice == '3':
                generator.run_comparison_demo()
            elif choice == '4':
                generator.run_rent_prediction_demo()
            elif choice == '5':
                print("\n🧠 Running Normal Equation Demo (Small Dataset - 37 samples)...")
                generator.run_algorithm_demo('normal_equation')
            elif choice == '6':
                print("\n🚀 Running Gradient Descent Demo (Large Dataset - 75 samples)...")
                generator.run_algorithm_demo('gradient_descent')
            elif choice == '7':
                print("\n🔬 Running Algorithm Comparison Demo...")
                generator.run_algorithm_comparison()
            elif choice == '8':
                print("Goodbye!")
                return
            else:
                print("Invalid choice. Running multi-feature demo by default...")
                generator.run_demo_mode()
        
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
    except Exception as e:
        print(f"An error occurred: {e}")

def show_menu():
    """Display the main menu options."""
    print("\n🎯 Choose Regression Mode:")
    print("1. Single-Feature Regression (bedrooms only)")
    print("2. Multi-Feature Regression (all 5 features)")
    print("3. Compare Both Models")
    print("4. Interactive Mode (custom input)")
    print("5. 🧠 Algorithm Demo: Normal Equation (small data)")
    print("6. 🚀 Algorithm Demo: Gradient Descent (large data)")
    print("7. 🔬 Algorithm Comparison (both algorithms)")
    print("8. Exit")
    print()

def show_help():
    """Display command line help."""
    print("\n📖 Usage:")
    print("  python main.py                 # Show interactive menu")
    print("  python main.py --single        # Single-feature regression")
    print("  python main.py --multi         # Multi-feature regression")
    print("  python main.py --compare       # Compare both models")
    print("  python main.py --interactive   # Custom input mode")
    print("  python main.py --normal        # Normal Equation demo")
    print("  python main.py --gradient      # Gradient Descent demo")
    print("  python main.py --algorithms    # Algorithm comparison")
    print()

if __name__ == "__main__":
    main()