-- Aria (III) (5-123H): EX BURST When Aria (III) enters the field, you may
-- search for 1 [Job (Warrior of Light)] Forward and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward", job = "Warrior of Light" })
    if card then ctx:add_to_hand(card) end
end
return { on_enter = find, on_ex_burst = find }
