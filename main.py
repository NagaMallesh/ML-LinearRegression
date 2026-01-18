from src.utils.model_generator import ModelGenerator

def main():
    """Main function to run the rent prediction application."""
    print("=" * 50)
    print("     RENT PREDICTION SYSTEM")
    print("=" * 50)
    
    generator = ModelGenerator()
    
    try:
        # Run the complete dem3o
        generator.run_rent_prediction_demo()
        
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()