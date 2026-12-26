-- Hauyn (4-001H): If you control 3 or more [Category (WOFF)] Characters other
-- than Hauyn, Hauyn gains +4000 power. If you control 5 or more [Category
-- (WOFF)] Characters other than Hauyn, Hauyn gains +1000 power and Brave.
-- "Other than Hauyn" is other than this card (CR 5.2.4.1).
local function others(count)
    return { kind = "Character", scope = "mine", category = "WOFF", exclude_self = true, min = count }
end

return {
    power_grants = {
        { amount = 4000, scale = "self", condition = others(3) },
        { amount = 1000, scale = "self", condition = others(5) },
    },
    conditional_keywords = { { keyword = "Brave", condition = others(5) } },
}
