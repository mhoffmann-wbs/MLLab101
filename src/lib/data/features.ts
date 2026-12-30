import { createRng } from '#lib/ml/rng.ts';

/**
 * Datasets for the Data & features chapter. All are seeded and rounded so that the Python
 * snippets can list them exactly.
 */

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const round = (v: number, digits = 0) => Number(v.toFixed(digits));

// --- Cyclical features --------------------------------------------------------------------

/** One temperature reading: hour of day (0–23) and °C. */
export interface HourReading {
	hour: number;
	temp: number;
}

/** True daily temperature curve: 14 °C on average, warmest at 15:00, coldest at 3:00. */
export const tempTruth = (hour: number) => 14 + 5 * Math.cos((2 * Math.PI * (hour - 15)) / 24);

/**
 * Encoding a cycle: 36 training readings at random hours of three days (some hours have none)
 * and a test set of two full days, one reading per hour. Noise sd 0.8 °C, rounded to 0.1 °C.
 */
export function hourlyTemps(seed = 1): { train: HourReading[]; test: HourReading[] } {
	const rng = createRng(seed);
	const reading = (hour: number) => ({
		hour,
		temp: round(tempTruth(hour) + rng.normal(0, 0.8), 1)
	});
	const train = Array.from({ length: 36 }, () => reading(Math.floor(rng.next() * 24)));
	const test = Array.from({ length: 48 }, (_, i) => reading(i % 24));
	return { train, test };
}

// --- Feature scaling ----------------------------------------------------------------------

/** A flat: living area in m², distance to the centre in km, monthly rent in €. */
export interface Flat {
	size: number;
	distance: number;
	rent: number;
}

/**
 * Rent = 300 + 9 · size − 60 · distance + noise (sd 70). Size spans about 100 m² and distance
 * about 15 km, yet both move the rent by about the same amount (≈ 900 €). Size and distance are
 * drawn independently. Size in whole m², distance to 0.1 km, rent in whole €.
 */
export function flats(seed = 31, n = 40): Flat[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const size = Math.round(25 + rng.next() * 100);
		const distance = round(0.5 + rng.next() * 14.5, 1);
		const rent = Math.round(300 + 9 * size - 60 * distance + rng.normal(0, 70));
		return { size, distance, rent: clamp(rent, 100, 2000) };
	});
}

export const FLAT_SIZE_DOMAIN: [number, number] = [20, 130];
export const FLAT_DISTANCE_DOMAIN: [number, number] = [0, 16];

/** A flat for clustering: living area in m², distance to the centre in km, and where it is. */
export interface PlacedFlat {
	size: number;
	distance: number;
	/** 0 = centre, 1 = suburb. Only used to score a clustering, never by K-Means itself. */
	area: 0 | 1;
}

/**
 * Feature scaling with K-Means: 30 flats in the centre (distance ≈ 1.5 km, sd 0.5) and 30 in a
 * suburb (≈ 8 km, sd 0.8), each with a size drawn uniformly from 35–135 m². In km the size
 * column spreads about ten times as much, so K-Means splits small from large flats; in metres
 * or standardised it finds centre and suburb.
 */
export function placedFlats(seed = 1): PlacedFlat[] {
	const rng = createRng(seed);
	const out: PlacedFlat[] = [];
	for (const [area, mu, sd] of [
		[0, 1.5, 0.5],
		[1, 8, 0.8]
	] as const)
		for (let i = 0; i < 30; i++)
			out.push({
				area,
				size: round(35 + 100 * rng.next()),
				distance: round(Math.max(0.2, rng.normal(mu, sd)), 1)
			});
	return out;
}

/** The three very high incomes added to `householdIncomes`, in k€. */
export const EXTREME_INCOMES = [265, 410, 780];

/**
 * Yearly household income in k€ for the scaler gallery: `n` households drawn log-normally
 * (median ≈ 42 k€, long right tail), to one decimal, in drawing order. `EXTREME_INCOMES` are the
 * optional outliers on top.
 */
export function householdIncomes(seed = 52, n = 57): number[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => round(Math.exp(rng.normal(Math.log(42), 0.45)), 1));
}

// --- Encoding categories ------------------------------------------------------------------

export const DISTRICTS = ['Harbour', 'Hillside', 'Market', 'Station'] as const;
export type District = (typeof DISTRICTS)[number];

/** Rent premium of each district over Market, in €. No order of the names matches it. */
export const DISTRICT_PREMIUM: Record<District, number> = {
	Harbour: 180,
	Hillside: 380,
	Market: 0,
	Station: -120
};

export interface DistrictFlat {
	size: number;
	district: District;
	rent: number;
}

/** Rent = 350 + 10 · size + district premium + noise (sd 60); ten flats per district, shuffled. */
export function districtFlats(seed = 41, perDistrict = 10): DistrictFlat[] {
	const rng = createRng(seed);
	const rows: DistrictFlat[] = [];
	for (const district of DISTRICTS) {
		for (let i = 0; i < perDistrict; i++) {
			const size = Math.round(30 + rng.next() * 80);
			const rent = Math.round(350 + 10 * size + DISTRICT_PREMIUM[district] + rng.normal(0, 60));
			rows.push({ size, district, rent });
		}
	}
	// Fisher–Yates, so the districts are mixed in the table
	for (let i = rows.length - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[rows[i], rows[j]] = [rows[j], rows[i]];
	}
	return rows;
}

/** Street of a flat: many levels, and some of them are rare. */
export const STREET_COUNT = 100;
export const STREETS = Array.from(
	{ length: STREET_COUNT },
	(_, k) => `S${String(k + 1).padStart(3, '0')}`
);

export interface StreetFlat {
	size: number;
	street: string;
	rent: number;
}

/**
 * Flats on 30 streets for target encoding. Each street has its own rent premium (normal, sd
 * 150 €, to 10 €), and some streets are much more common than others (weight ∝ 1 / rank).
 * Rent = 300 + 10 · size + premium + noise (sd 80). Rows 0–59 are the training set, rows
 * 60–99 the test set, so a few test streets never appear in training.
 */
export function streetFlats(
	seed = 69,
	n = 200
): { rows: StreetFlat[]; premium: Record<string, number> } {
	const rng = createRng(seed);
	const premium = Object.fromEntries(
		STREETS.map((s) => [s, Math.round(rng.normal(0, 150) / 10) * 10])
	) as Record<string, number>;
	const weights = STREETS.map((_, k) => (k + 1) ** -0.6);
	const total = weights.reduce((a, b) => a + b, 0);
	const pick = () => {
		let u = rng.next() * total;
		for (let k = 0; k < STREETS.length; k++) {
			u -= weights[k];
			if (u < 0) return STREETS[k];
		}
		return STREETS[STREETS.length - 1];
	};
	const rows = Array.from({ length: n }, () => {
		const street = pick();
		const size = Math.round(30 + rng.next() * 80);
		const rent = Math.round(300 + 10 * size + premium[street] + rng.normal(0, 150));
		return { size, street, rent };
	});
	return { rows, premium };
}

export const STREET_TRAIN_SIZE = 120;

/** Districts for the rare-and-unknown example: four common, three rare, one only in the test set. */
export const RARE_DISTRICTS = [
	'Harbour',
	'Hillside',
	'Market',
	'Station',
	'Northfield',
	'Brookside',
	'Meadows',
	'Newfield'
] as const;
export type RareDistrict = (typeof RARE_DISTRICTS)[number];

/** Rent premium over Market, in €. The rare districts and the new one are alike: small outskirts, a bit cheaper. */
export const RARE_PREMIUM: Record<RareDistrict, number> = {
	Harbour: 180,
	Hillside: 380,
	Market: 0,
	Station: -120,
	Northfield: -60,
	Brookside: -40,
	Meadows: -90,
	Newfield: -70
};

/** Flats per district. Newfield never appears in training. */
export const RARE_COUNTS: Record<'train' | 'test', Record<RareDistrict, number>> = {
	train: {
		Harbour: 8,
		Hillside: 8,
		Market: 8,
		Station: 8,
		Northfield: 2,
		Brookside: 1,
		Meadows: 2,
		Newfield: 0
	},
	test: {
		Harbour: 4,
		Hillside: 4,
		Market: 4,
		Station: 4,
		Northfield: 3,
		Brookside: 3,
		Meadows: 3,
		Newfield: 4
	}
};

export interface RareFlat {
	size: number;
	district: RareDistrict;
	rent: number;
}

/**
 * Flats for one-hot encoding with rare and unseen categories. Rent = 350 + 10 · size + premium
 * + noise (sd 60). 37 training and 29 test flats, each set shuffled.
 */
export function rareDistrictFlats(seed = 4): { train: RareFlat[]; test: RareFlat[] } {
	const rng = createRng(seed);
	const make = (counts: Record<RareDistrict, number>) => {
		const rows: RareFlat[] = [];
		for (const district of RARE_DISTRICTS)
			for (let i = 0; i < counts[district]; i++) {
				const size = Math.round(30 + rng.next() * 80);
				const rent = Math.round(350 + 10 * size + RARE_PREMIUM[district] + rng.normal(0, 60));
				rows.push({ size, district, rent });
			}
		for (let i = rows.length - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[rows[i], rows[j]] = [rows[j], rows[i]];
		}
		return rows;
	};
	return { train: make(RARE_COUNTS.train), test: make(RARE_COUNTS.test) };
}

/** Energy efficiency classes, best first. */
export const ENERGY_CLASSES = ['A', 'B', 'C', 'D', 'E', 'F', 'G'] as const;
export type EnergyClass = (typeof ENERGY_CLASSES)[number];

/** Rent premium of each class over D, in €: falls from A to G in roughly even steps. */
export const ENERGY_PREMIUM: Record<EnergyClass, number> = {
	A: 200,
	B: 140,
	C: 80,
	D: 0,
	E: -60,
	F: -110,
	G: -170
};

/** Flats per class: A and G are rare in the training set (one flat each). */
export const ENERGY_COUNTS: Record<'train' | 'test', Record<EnergyClass, number>> = {
	train: { A: 1, B: 4, C: 8, D: 12, E: 10, F: 4, G: 1 },
	test: { A: 3, B: 4, C: 7, D: 8, E: 7, F: 4, G: 3 }
};

export interface EnergyFlat {
	size: number;
	energy: EnergyClass;
	rent: number;
}

/**
 * Flats with an ordered category for the one-hot section's second example. Rent = 350 +
 * 10 · size + class premium + noise (sd 60). 40 training and 36 test flats, each set shuffled.
 */
export function energyFlats(seed = 18): { train: EnergyFlat[]; test: EnergyFlat[] } {
	const rng = createRng(seed);
	const make = (counts: Record<EnergyClass, number>) => {
		const rows: EnergyFlat[] = [];
		for (const energy of ENERGY_CLASSES)
			for (let i = 0; i < counts[energy]; i++) {
				const size = Math.round(30 + rng.next() * 80);
				const rent = Math.round(350 + 10 * size + ENERGY_PREMIUM[energy] + rng.normal(0, 60));
				rows.push({ size, energy, rent });
			}
		for (let i = rows.length - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[rows[i], rows[j]] = [rows[j], rows[i]];
		}
		return rows;
	};
	return { train: make(ENERGY_COUNTS.train), test: make(ENERGY_COUNTS.test) };
}

/** Twelve districts for the gradient-boosting section, in alphabetical order (= ordinal codes 0–11). */
export const CITY_DISTRICTS = [
	'Abbey',
	'Bridge',
	'Castle',
	'Docks',
	'Elm Park',
	'Fairview',
	'Garden',
	'Harbour',
	'Hillside',
	'Market',
	'Old Town',
	'Station'
] as const;
export type CityDistrict = (typeof CITY_DISTRICTS)[number];

/** Rent premium of each district, in €. Expensive and cheap districts alternate along the alphabet. */
export const CITY_PREMIUM: Record<CityDistrict, number> = {
	Abbey: 260,
	Bridge: -140,
	Castle: 380,
	Docks: -60,
	'Elm Park': 120,
	Fairview: -200,
	Garden: 300,
	Harbour: 0,
	Hillside: 440,
	Market: -100,
	'Old Town': 200,
	Station: -240
};

/** Training flats per district (the test set has half as many, rounded up). */
export const CITY_TRAIN_COUNTS: Record<CityDistrict, number> = {
	Abbey: 18,
	Bridge: 26,
	Castle: 14,
	Docks: 30,
	'Elm Park': 20,
	Fairview: 24,
	Garden: 16,
	Harbour: 28,
	Hillside: 12,
	Market: 30,
	'Old Town': 18,
	Station: 24
};

export interface CityFlat {
	size: number;
	/** Index into CITY_DISTRICTS. */
	district: number;
	rent: number;
}

/**
 * Flats in twelve districts. Rent = 350 + 10 · size + premium + noise (sd 60). 260 training and
 * 130 test flats, each set shuffled.
 */
export function cityFlats(seed = 27): { train: CityFlat[]; test: CityFlat[] } {
	const rng = createRng(seed);
	const make = (test: boolean) => {
		const rows: CityFlat[] = [];
		CITY_DISTRICTS.forEach((d, k) => {
			const n = test ? Math.ceil(CITY_TRAIN_COUNTS[d] / 2) : CITY_TRAIN_COUNTS[d];
			for (let i = 0; i < n; i++) {
				const size = Math.round(30 + rng.next() * 80);
				const rent = Math.round(350 + 10 * size + CITY_PREMIUM[d] + rng.normal(0, 60));
				rows.push({ size, district: k, rent });
			}
		});
		for (let i = rows.length - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[rows[i], rows[j]] = [rows[j], rows[i]];
		}
		return rows;
	};
	return { train: make(false), test: make(true) };
}

// --- Polynomial and interaction features --------------------------------------------------

/** Bike rentals in one hour at a station, by temperature (°C) and whether it is a weekend day. */
export interface BikeHour {
	temp: number;
	weekend: 0 | 1;
	rentals: number;
}

/**
 * The true curve: rentals rise with temperature and fall again when it gets hot (a square
 * term), and on weekends they react more strongly to temperature (an interaction):
 * rentals = 30 + 9·t − 0.22·t² + weekend · 2.4·(t − 10).
 */
export const bikeTruth = (temp: number, weekend: number) =>
	30 + 9 * temp - 0.22 * temp ** 2 + weekend * 2.4 * (temp - 10);

export const BIKE_NOISE_SD = 10;
export const BIKE_TEMP_DOMAIN: [number, number] = [0, 35];

/** 60 hours: the first 40 are the training set, the last 20 the test set. Temp to 0.5 °C. */
export function bikeHours(seed = 51, n = 60): BikeHour[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const temp = round(Math.round((1 + rng.next() * 33) * 2) / 2, 1);
		const weekend: 0 | 1 = rng.next() < 0.4 ? 1 : 0;
		const rentals = Math.round(
			clamp(bikeTruth(temp, weekend) + rng.normal(0, BIKE_NOISE_SD), 0, 400)
		);
		return { temp, weekend, rentals };
	});
}

export const BIKE_TRAIN_SIZE = 40;

// --- Feature selection --------------------------------------------------------------------

/** Column names of `listings`, in table order. The last three have nothing to do with rent. */
export const LISTING_FEATURES = [
	'size',
	'distance',
	'age',
	'balcony',
	'floor',
	'rooms',
	'photos',
	'streetLength',
	'dayListed'
] as const;
export type ListingFeature = (typeof LISTING_FEATURES)[number];

export type Listing = Record<ListingFeature, number> & { rent: number };

/**
 * Flat listings with nine candidate features. Rent = 300 + 10·size − 35·distance − 3·age
 * + 90·balcony + 8·floor + noise (sd 90). `rooms` follows size closely (redundant); photos,
 * street-name length and day of the month listed are pure noise. Rows 0–29 are the training
 * set (selection by CV), rows 30–49 the test set.
 */
export function listings(seed = 166, n = 50): Listing[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const size = Math.round(30 + rng.next() * 90);
		const distance = round(0.5 + rng.next() * 12, 1);
		const age = Math.round(rng.next() * 80);
		const balcony = rng.next() < 0.5 ? 1 : 0;
		const floor = Math.floor(rng.next() * 7);
		const rooms = clamp(Math.round(size / 28 + rng.normal(0, 0.4)), 1, 6);
		const photos = 3 + Math.floor(rng.next() * 23);
		const streetLength = 5 + Math.floor(rng.next() * 16);
		const dayListed = 1 + Math.floor(rng.next() * 28);
		const rent = Math.round(
			300 + 10 * size - 35 * distance - 3 * age + 90 * balcony + 8 * floor + rng.normal(0, 90)
		);
		return { size, distance, age, balcony, floor, rooms, photos, streetLength, dayListed, rent };
	});
}

export const LISTING_TRAIN_SIZE = 30;

// --- Data leakage -------------------------------------------------------------------------

/**
 * One library loan. Known at checkout: the book's pages, how many earlier loans this member
 * returned late, whether the loan falls in exam season, and years of membership. Known only
 * afterwards: the number of reminder letters sent. `late` is the target (returned after the
 * due date).
 */
export interface Loan {
	pages: number;
	prevLate: number;
	examSeason: 0 | 1;
	memberYears: number;
	reminders: number;
	late: 0 | 1;
}

export const LOAN_FEATURES = [
	'pages',
	'prevLate',
	'examSeason',
	'memberYears',
	'reminders'
] as const;
export type LoanFeature = (typeof LOAN_FEATURES)[number];

/** Features that exist only after the loan has ended. */
export const LOAN_FUTURE_FEATURES: readonly LoanFeature[] = ['reminders'];

function loan(rng: ReturnType<typeof createRng>): Loan {
	const pages = Math.round(80 + rng.next() * 620);
	const prevLate = Math.min(5, rng.poisson(0.9));
	const examSeason: 0 | 1 = rng.next() < 0.3 ? 1 : 0;
	const memberYears = Math.floor(rng.next() * 15);
	const z = -0.3 + 0.008 * (pages - 300) + 1.2 * prevLate + 2 * examSeason - 0.3 * memberYears;
	const late: 0 | 1 = rng.next() < 1 / (1 + Math.exp(-z)) ? 1 : 0;
	// A reminder goes out a week after the due date, so only late loans get them
	const reminders = late ? 1 + Math.floor(rng.next() * 3) : 0;
	return { pages, prevLate, examSeason, memberYears, reminders, late };
}

/** Past loans, all ended: every column is filled in, including the reminders. */
export function pastLoans(seed = 77, n = 120): Loan[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => loan(rng));
}

/**
 * Next month's loans, to be predicted at checkout. Their true outcome is known here (for
 * scoring), but at checkout no reminder has been sent yet: `atCheckout` sets reminders to 0.
 */
export function newLoans(seed = 78, n = 60): Loan[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => loan(rng));
}

export const atCheckout = (l: Loan): Loan => ({ ...l, reminders: 0 });

// --- Building new features ----------------------------------------------------------------

/**
 * Four datasets whose target depends on a combination of two columns, plus a third column.
 * Each has 120 rows in random order; the first `CONSTRUCT_TRAIN_SIZE` train, the rest test.
 * `X` holds the three columns in the order of the example's column names.
 */
export interface ConstructData {
	X: number[][];
	y: number[];
}

export const CONSTRUCT_ROWS = 120;
export const CONSTRUCT_TRAIN_SIZE = 80;

/**
 * Loan applicants: net monthly income and monthly fixed costs (both in €, to 10 €), age in
 * years. Repaid (1) when what is left, income − costs, plus noise (sd 150 €) exceeds 400 €,
 * whatever the income. Age plays no part. Costs are 45–125 % of the income.
 */
export function loanApplicants(seed = 7, n = CONSTRUCT_ROWS): ConstructData {
	const rng = createRng(seed);
	const X: number[][] = [];
	const y: number[] = [];
	for (let i = 0; i < n; i++) {
		const income = Math.round(150 + rng.next() * 450) * 10;
		const costs = Math.round((income * (0.45 + rng.next() * 0.8)) / 10) * 10;
		const age = 21 + Math.floor(rng.next() * 48);
		X.push([income, costs, age]);
		y.push(income - costs + rng.normal(0, 150) > 400 ? 1 : 0);
	}
	return { X, y };
}
export const loanTruth = (income: number, costs: number) => (income - costs > 400 ? 1 : 0);

/**
 * Courier trips: distance (km, to 0.1), average speed (km/h, whole), stops on the way (1–7).
 * Minutes = 60 · distance / speed + 4 per stop + 3 + noise (sd 1.5), whole minutes.
 */
export function courierTrips(seed = 12, n = CONSTRUCT_ROWS): ConstructData {
	const rng = createRng(seed);
	const X: number[][] = [];
	const y: number[] = [];
	for (let i = 0; i < n; i++) {
		const distance = round(1 + rng.next() * 24, 1);
		const speed = 12 + Math.floor(rng.next() * 49);
		const stops = 1 + Math.floor(rng.next() * 7);
		X.push([distance, speed, stops]);
		y.push(Math.round(courierTruth(distance, speed, stops) + rng.normal(0, 1.5)));
	}
	return { X, y };
}
export const courierTruth = (distance: number, speed: number, stops: number) =>
	(60 * distance) / speed + 4 * stops + 3;

/**
 * Carpets: length and width (m, to 0.1), pile height (mm, whole). Price = 20 + 40 € per m² of
 * area + noise (sd 12), whole €. The pile height plays no part.
 */
export function carpets(seed = 5, n = CONSTRUCT_ROWS): ConstructData {
	const rng = createRng(seed);
	const X: number[][] = [];
	const y: number[] = [];
	for (let i = 0; i < n; i++) {
		const length = round(0.6 + rng.next() * 5.4, 1);
		const width = round(0.6 + rng.next() * 3.4, 1);
		const pile = 5 + Math.floor(rng.next() * 26);
		X.push([length, width, pile]);
		y.push(Math.round(carpetTruth(length, width) + rng.normal(0, 12)));
	}
	return { X, y };
}
export const carpetTruth = (length: number, width: number) => 20 + 40 * length * width;

/**
 * Hotel stays in January and February: check-out and check-in as day of the year (check-out
 * first, so that the difference of the first two columns is the number of nights), guests. Bill = 89 € per
 * night + 25 € per guest (one-off) + noise (sd 15), whole €. Stays last 1–14 nights.
 */
export function hotelStays(seed = 3, n = CONSTRUCT_ROWS): ConstructData {
	const rng = createRng(seed);
	const X: number[][] = [];
	const y: number[] = [];
	for (let i = 0; i < n; i++) {
		const checkIn = 1 + Math.floor(rng.next() * 60);
		const nights = 1 + Math.floor(rng.next() * 14);
		const guests = 1 + Math.floor(rng.next() * 4);
		X.push([checkIn + nights, checkIn, guests]);
		y.push(Math.round(hotelTruth(checkIn + nights, checkIn, guests) + rng.normal(0, 15)));
	}
	return { X, y };
}
export const hotelTruth = (checkOut: number, checkIn: number, guests: number) =>
	89 * (checkOut - checkIn) + 25 * guests;
