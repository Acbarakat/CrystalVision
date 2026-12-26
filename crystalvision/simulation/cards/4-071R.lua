-- Raya-O-Senna (4-071R): The [Card Name (A-Ruhn-Senna)] and [Card Name
-- (Kan-E-Senna)] you control cannot be chosen by your opponent's abilities.
return {
    unselectable_by = {
        { kind = "ability", opponent = true, target_name = "A-Ruhn-Senna" },
        { kind = "ability", opponent = true, target_name = "Kan-E-Senna" },
    },
}
