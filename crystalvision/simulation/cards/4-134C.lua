-- Brahne (4-134C): EX BURST When Brahne enters the field, you may search for 1
-- [Job (Standard Unit)] Forward and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward", job = "Standard Unit" })
    if card then ctx:add_to_hand(card) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
