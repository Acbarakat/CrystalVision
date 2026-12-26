-- Amber (16-065C): EX BURST When Amber enters the field, you may search for 1
-- [Card Name (Madam Edel)] or [Job (Morze's Soiree Member)] and add it to your
-- hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ any_of = { { name = "Madam Edel" }, { job = "Morze's Soiree Member" } } })
    if card then ctx:add_to_hand(card) end
end
return { on_enter = find, on_ex_burst = find }
