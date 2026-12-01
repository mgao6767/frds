/**
 * The shape a translation of `T` must have: the same keys, each a string
 * or a function of the same arguments as the English one.
 */
export type Translation<T> = {
  [K in keyof T]: T[K] extends (...a: infer A) => infer R ? (...a: A) => R : string;
};
