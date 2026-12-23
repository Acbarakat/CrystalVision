-- Yuna: When Yuna attacks, all Characters other than Light and Dark opponent
-- controls lose all their abilities until the end of the turn (the
-- Characters on the field as it resolves).
-- Spherechange 《S》: Name 1 Element and 1 Job. Yuna becomes the named Element
-- and Job until the end of the turn.
return {
    on_attack = function(ctx)
        for _, character in ipairs(ctx:all_matching({ kind = "Character", scope = "opponent" })) do
            if not (character:has_element("Light") or character:has_element("Dark")) then
                character:suppress_abilities()
            end
        end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local element = ctx:choose_element(false)
            local job = ctx:name_job()
            local yuna = ctx:source()
            if yuna == nil or not yuna:is_on_field() then return end
            yuna:set_named_element(element)
            yuna:set_named_job(job)
            ctx:enforce_field_limits()
        end,
    },
}
