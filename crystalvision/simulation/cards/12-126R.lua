-- Gawain (12-126R): When Gawain enters the field, you may search for up to 1
-- Fire [Job (Knight)] other than [Card Name (Gawain)] and up to 1 Water [Job
-- (Knight)] other than [Card Name (Gawain)] and add them to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        for _, element in ipairs({ "Fire", "Water" }) do
            local card = ctx:search({ job = "Knight", element = element, exclude_name = "Gawain" })
            if card then ctx:add_to_hand(card) end
        end
    end,
}
