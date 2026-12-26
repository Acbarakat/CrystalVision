-- Maina (11-060C): EX BURST When Maina enters the field, you may search for 1
-- [Job (Ninja)] Forward or [Card Name (Ninja)] Forward and add it to your
-- hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward", any_of = { { job = "Ninja" }, { name = "Ninja" } } })
    if card then ctx:add_to_hand(card) end
end
return { on_enter = find, on_ex_burst = find }
