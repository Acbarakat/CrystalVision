-- Steiner (3-137R): EX BURST When Steiner enters the field, you may search
-- for 1 [Category (IX)] Character and add it to your hand.
-- If you control a [Category (IX)] Character other than Steiner, Steiner
-- gains +1000 power.
local function search_ix(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Character", category = "IX" })
    if card then ctx:add_to_hand(card) end
end
return {
    power_grants = {
        {
            amount = 1000,
            scale = "self",
            condition = { scope = "mine", category = "IX", exclude_self = true, min = 1 },
        },
    },
    on_enter = search_ix,
    on_ex_burst = search_ix,
}
