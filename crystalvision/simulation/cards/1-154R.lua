-- Vaan: draw on entry; when Vaan attacks as part of a party, draw then discard.
return { on_enter = function(ctx) ctx:draw(1) end,
    on_attack = function(ctx)
        if not ctx:is_party_attack() then return end
        ctx:draw(1)
        ctx:discard_card_mandatory()
    end }
