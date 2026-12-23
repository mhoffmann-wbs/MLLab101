import { error } from '@sveltejs/kit';
import { dev } from '$app/env';

export const prerender = false;

export function load() {
	if (!dev) error(404);
}
