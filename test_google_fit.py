from google_fit_integration import GoogleFitClient
import json


def main():
    print("=" * 60)
    print("🏥 Google Fit Integration Test")
    print("=" * 60)

    # Initialize client
    client = GoogleFitClient()

    # Check if already authenticated
    if not client.is_authenticated():
        print("\n⚠ Not authenticated. Starting OAuth flow...")
        print("📱 Your browser will open for authorization.")
        print("✓ Authorize the app to access your Google Fit data.")

        try:
            client.authenticate()
        except FileNotFoundError as e:
            print(f"\n{e}")
            return
        except Exception as e:
            print(f"\n❌ Authentication failed: {e}")
            return
    else:
        print("\n✓ Already authenticated!")

    # Fetch health data
    print("\n" + "=" * 60)
    print("📊 Fetching your health data...")
    print("=" * 60)

    try:
        # Get last 7 days of data
        data = client.get_health_data(days=7)

        # Display summary
        print("\n📈 HEALTH DATA SUMMARY (Last 7 Days)")
        print("=" * 60)

        if data['heart_rate']['average']:
            print(f"❤️  Heart Rate:")
            print(f"   Average: {data['heart_rate']['average']} bpm")
            if data['heart_rate']['resting_average']:
                print(f"   Resting: {data['heart_rate']['resting_average']} bpm")
            print(f"   Min: {data['heart_rate']['min']} bpm")
            print(f"   Max: {data['heart_rate']['max']} bpm")

        if data['steps']['total']:
            print(f"\n👟 Steps:")
            print(f"   Total: {data['steps']['total']:,} steps")
            print(f"   Daily Average: {data['steps']['daily_average']:,} steps")

        if data['sleep']['average_hours']:
            print(f"\n😴 Sleep:")
            print(f"   Average: {data['sleep']['average_hours']} hours/night")
            print(f"   Total: {data['sleep']['total_hours']} hours")

        if data['calories']['total']:
            print(f"\n🔥 Calories:")
            print(f"   Total Burned: {data['calories']['total']:,} kcal")
            print(f"   Daily Average: {data['calories']['daily_average']:,} kcal")

        if data['distance']['total_km']:
            print(f"\n🚶 Distance:")
            print(f"   Total: {data['distance']['total_km']} km")
            print(f"   Daily Average: {data['distance']['daily_average_km']} km")

        if data['weight']['latest']:
            print(f"\n⚖️  Weight:")
            print(f"   Latest: {data['weight']['latest']} kg")

        if data['blood_pressure']['readings']:
            print(f"\n🩸 Blood Pressure:")
            print(
                f"   Average: {data['blood_pressure']['average_systolic']}/{data['blood_pressure']['average_diastolic']} mmHg")
            print(f"   Readings: {len(data['blood_pressure']['readings'])}")

        if data['oxygen_saturation']['readings']:
            print(f"\n🫁 Oxygen Saturation (SpO2):")
            print(f"   Average: {data['oxygen_saturation']['average']}%")
            print(f"   Readings: {len(data['oxygen_saturation']['readings'])}")

        print("\n" + "=" * 60)
        print("✅ Test completed successfully!")
        print("=" * 60)

        # Save full data to file for inspection
        with open('google_fit_data.json', 'w') as f:
            json.dump(data, f, indent=2, default=str)
        print("\n💾 Full data saved to: google_fit_data.json")

    except Exception as e:
        print(f"\n❌ Error fetching data: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()