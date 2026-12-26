-- Gilgamesh (FFBE) (14-023L): If you have 3 or more different Elements among
-- cards in your Break Zone, Gilgamesh (FFBE) gains +1000 power, Haste and
-- First Strike, and if you have 7 or more, Gilgamesh (FFBE) also gains Brave
-- and "Gilgamesh (FFBE) can attack 3 times in the same turn."
-- When Gilgamesh (FFBE) attacks, choose 1 Character. If you have 5 or more
-- different Elements among cards in your Break Zone, dull it and Freeze it.
local function elements(minimum)
    return { zone = "break_zone", scope = "mine", distinct = "element", min = minimum }
end
return {
    power_grants = { { amount = 1000, scale = "self", condition = elements(3) } },
    conditional_keywords = {
        { keyword = "Haste", condition = elements(3) },
        { keyword = "First Strike", condition = elements(3) },
        { keyword = "Brave", condition = elements(7) },
    },
    attack_limit = { amount = 3, condition = elements(7) },
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Character" })
        if target and ctx:condition(elements(5)) then
            target:dull()
            target:freeze()
        end
    end,
}
