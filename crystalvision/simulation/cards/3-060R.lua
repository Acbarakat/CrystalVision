-- Tsukinowa (3-060R): Tsukinowa cannot be blocked by a Forward of cost 3 or
-- more. (printed restriction, read from the card text)
-- If you control [Card Name (Edge)], Tsukinowa gains Haste.
return {
    conditional_keywords = { { keyword = "Haste", control_name = "Edge" } },
}
